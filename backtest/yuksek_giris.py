"""yüksek — daha iyi GİRİŞ yeri araştırması (30 Kas 2026).

Sinyal: canlı sistemle aynı — günün İLK yüksek sinyali (sistem/yuksek.py), 11:30 NY sonrası ve gün ≤ %20.
Sinyalden 16:00'a kadar 1 dk mumlar + göstergeler önbelleğe alınır (sonuc/yuksek_giris_onbellek.pkl), sonra
giriş × çıkış ızgarası denenir. Eğitim < 2026-06-11 ≤ sınav. Maliyet %0,7. Limit dolumu: seviyenin %0,5 altı işlem.

Giriş aileleri (hepsi sinyalden sonraki BEKLE mum içinde):
  limit%k      : sinyal kapanışı −%k limit (mevcut k=5)
  atr×m        : sinyal kapanışı − m × ATR14(1 dk)
  vwap / ema20 : fiyat seans VWAP'ına / EMA20'ye (önceki mumun değeri) inince limit
  fib f        : sinyal kapanışı − f × (sinyal kapanışı − 09:30 sonrası gün dibi)
  onay k       : önce −%k'ya değsin, sonra ilk "dönüş" mumu (yeşil + önceki mumun tepesi üstünde kapanış) kapanışından al
Seçim (kırmızı ≤ 0,43): sinyal ile dolum arasındaki mumların kırmızı oranı — hem açık hem kapalı denenir.
Çıkış: +H hedef / −S stop (mum dibi) / 15:59; yarım: yarısı +5, yarısı +20.

    py -m backtest.yuksek_giris hazirla   → önbellek (~10 dk)
    py -m backtest.yuksek_giris           → rapor sonuc/yuksek_giris.txt
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
ONBELLEK = KOK / "sonuc" / "yuksek_giris_onbellek.pkl"
RAPOR = KOK / "sonuc" / "yuksek_giris.txt"
SINAV = date(2026, 6, 11)
MALIYET, DOLUM_ALTI, KIRMIZI_MAX = 0.7, 0.5, 0.43


# ───────────────────────── önbellek ─────────────────────────
def _sinyal_kaydi(x: pd.DataFrame, pc: float) -> dict | None:
    ts = x["timestamp"]
    s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    x, s = x[s < 16.0], s[s < 16.0]
    if len(x) < 40:
        return None
    dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000_000
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    g = S.gostergeler(o, h, l, c, v)
    Y.GUNLUK_MAX = 1
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, g, pc, int(dks[0]))
    if not idx:
        return None
    i = idx[0]
    gun = (c[i] / pc - 1) * 100
    if s[i] < 11.5 or gun > 20:
        return None
    rth = s >= 9.5
    vwap = np.cumsum(np.where(rth, c * v, 0)) / np.maximum(np.cumsum(np.where(rth, v, 0)), 1e-9)
    e9, e20 = S.ema(c, 9), S.ema(c, 20)
    dip = np.minimum.accumulate(np.where(rth, l, np.inf))
    son = slice(i, len(c))
    return {"sym": None, "saat": s[i], "gun": gun, "sc": c[i], "atr": g.atr[i], "dip": dip[i],
            "o": o[son], "h": h[son], "l": l[son], "c": c[son], "vwap": vwap[son], "e9": e9[son], "e20": e20[son],
            "vort": v[max(0, i - 30):i].mean(), "v": v[son]}


def gun_isle(args) -> list[dict]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        k = _sinyal_kaydi(x.sort_values("timestamp"), float(onceki[sym]))
        if k:
            out.append(k | {"sym": sym, "gun_tarih": gun})
    return out


def hazirla() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl")
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = [(date.fromisoformat(p.stem),
              g[g["day"] == date.fromisoformat(p.stem)].drop_duplicates("symbol").set_index("symbol")["prev_close"])
             for p in sorted((VERI / "dk").glob("*.pkl"))]
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 50 == 0:
                print(f"{n}/{len(isler)} · {len(out)}", flush=True)
    pd.to_pickle(out, ONBELLEK)
    print("sinyal", len(out))


# ───────────────────────── giriş ─────────────────────────
def _limit_dolum(k: dict, seviye: np.ndarray, bekle: int) -> int | None:
    """seviye[j]: j. mumda geçerli limit (önceden bilinen). Dolum mumu indeksi."""
    son = min(len(k["c"]), 1 + bekle)
    for j in range(1, son):
        sv = seviye[j]
        if sv == sv and k["l"][j] <= sv * (1 - DOLUM_ALTI / 100):
            return j
    return None


def giris(k: dict, aile: str, p: float, bekle: int) -> tuple[int, float] | None:
    """(giriş mumu, giriş fiyatı). Limitlerde fiyat = min(seviye, açılış); onayda kapanış."""
    n = len(k["c"])
    sc = k["sc"]
    if aile == "limit":
        sev = np.full(n, sc * (1 - p / 100))
    elif aile == "atr":
        if not k["atr"] == k["atr"]:
            return None
        sev = np.full(n, sc - p * k["atr"])
    elif aile in ("vwap", "e20"):
        ser = k["vwap" if aile == "vwap" else "e20"]
        sev = np.concatenate([[np.nan], ser[:-1]]) * (1 - p / 100)
    elif aile == "fib":
        if not np.isfinite(k["dip"]) or k["dip"] >= sc:
            return None
        sev = np.full(n, sc - p * (sc - k["dip"]))
    elif aile == "onay":
        esik = sc * (1 - p / 100)
        son = min(n, 1 + bekle)
        dokundu = False
        for j in range(1, son):
            if not dokundu:
                dokundu = k["l"][j] <= esik
                continue
            if k["c"][j] > k["o"][j] and k["c"][j] > k["h"][j - 1]:
                return j, k["c"][j]
        return None
    else:
        raise ValueError(aile)
    j = _limit_dolum(k, sev, bekle)
    if j is None:
        return None
    return j, min(sev[j], k["o"][j])


def kirmizi(k: dict, j: int) -> float | None:
    if j <= 1:
        return None
    return float((k["c"][1:j] < k["o"][1:j]).mean())


# ───────────────────────── çıkış ─────────────────────────
def cikis(k: dict, j: int, e: float, hedef: float, stop: float, yarim: bool) -> float:
    o, h, l, c = k["o"], k["h"], k["l"], k["c"]
    st = e * (1 - stop / 100)
    hedefler = [(5.0, 0.5), (20.0, 0.5)] if yarim else [(hedef, 1.0)]
    kalan, top = 1.0, 0.0
    acik = list(hedefler)
    if l[j] <= st:                         # dolum mumunda stop (aynı mum → stop sayılır)
        return -stop
    for t in range(j + 1, len(c)):
        if l[t] <= st:
            return top + kalan * (min(st, o[t]) / e - 1) * 100
        for hd in list(acik):
            fiyat = e * (1 + hd[0] / 100)
            if h[t] >= fiyat:
                top += hd[1] * (max(fiyat, o[t]) / e - 1) * 100
                kalan -= hd[1]
                acik.remove(hd)
        if kalan <= 1e-9:
            return top
    return top + kalan * (c[-1] / e - 1) * 100


# ───────────────────────── ızgara ─────────────────────────
GIRISLER = ([("limit", p) for p in (3, 4, 5, 6, 7, 8)] + [("atr", m) for m in (3, 5, 8, 12)]
            + [("vwap", p) for p in (0, 1)] + [("e20", p) for p in (0, 1)] + [("fib", f) for f in (0.382, 0.5, 0.618)]
            + [("onay", p) for p in (3, 5)])
CIKISLAR = [(5, 8, False), (4, 8, False), (7, 8, False), (10, 8, False), (5, 6, False), (5, 10, False),
            (5, 15, False), (0, 8, True)]


def izgara(kayitlar: list[dict], bekle_listesi=(30, 60)) -> pd.DataFrame:
    satir = []
    for aile, p in GIRISLER:
        for bekle in bekle_listesi:
            for k in kayitlar:
                g = giris(k, aile, p, bekle)
                if g is None:
                    continue
                j, e = g
                kr = kirmizi(k, j)
                base = {"aile": aile, "p": p, "bekle": bekle, "gun_tarih": k["gun_tarih"], "sym": k["sym"],
                        "kir_ok": kr is not None and kr <= KIRMIZI_MAX, "derinlik": (e / k["sc"] - 1) * 100,
                        "saat": k["saat"]}
                for hd, st, yr in CIKISLAR:
                    satir.append(base | {"cikis": "yarım 5/20" if yr else f"+{hd}/−{st}",
                                         "r": cikis(k, j, e, hd, st, yr)})
    t = pd.DataFrame(satir)
    t["R"] = t["r"] - MALIYET
    return t


def ozet(t: pd.DataFrame) -> pd.DataFrame:
    gt = pd.to_datetime(t["gun_tarih"])
    t = t.assign(sinav=gt.dt.date >= SINAV, ay=gt.dt.to_period("M"))
    anahtar = ["aile", "p", "bekle", "secim", "cikis"]
    a = t.groupby(anahtar).agg(n=("R", "size"), ort=("R", "mean"), toplam=("R", "sum"),
                               kazan=("R", lambda x: (x > 0).mean() * 100))
    e = t[~t.sinav].groupby(anahtar)["R"].mean().rename("eğitim")
    s = t[t.sinav].groupby(anahtar)["R"].mean().rename("sınav")
    ay = t.groupby(anahtar + ["ay"])["R"].mean().gt(0).groupby(anahtar).agg(lambda x: f"{x.sum()}/{len(x)}").rename("artı ay")
    return a.join(e).join(s).join(ay).reset_index()


def main() -> None:
    kayitlar = pd.read_pickle(ONBELLEK)
    print("sinyal", len(kayitlar), flush=True)
    t = izgara(kayitlar)
    t.to_pickle(KOK / "sonuc" / "yuksek_giris.pkl")
    tum = pd.concat([t.assign(secim="hepsi"), t[t.kir_ok].assign(secim="kırmızı≤0,43")])
    o = ozet(tum)
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.float_format", "{:.2f}".format):
        metin = "MEVCUT = limit 5 · bekle 30 · kırmızı≤0,43 · +5/−8\n\n"
        metin += str(o[o.cikis == "+5/−8"].sort_values("toplam", ascending=False).to_string(index=False))
        metin += "\n\nÇIKIŞLAR (giriş limit 5 · bekle 30 · kırmızı):\n"
        metin += str(o[(o.aile == "limit") & (o.p == 5) & (o.bekle == 30) & (o.secim == "kırmızı≤0,43")].to_string(index=False))
        metin += "\n\nEN İYİ 25 (toplam, iki dönem de artı, n≥300):\n"
        iyi = o[(o["eğitim"] > 0) & (o["sınav"] > 0) & (o.n >= 300)].sort_values("toplam", ascending=False).head(25)
        metin += str(iyi.to_string(index=False))
    RAPOR.write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    hazirla() if len(sys.argv) > 1 and sys.argv[1] == "hazirla" else main()
