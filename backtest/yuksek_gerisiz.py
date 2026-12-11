"""'yüksek' — −%5 geri çekilme kuralı GEREKLİ Mİ? (11 Ara 2026, kullanıcı: "kullanmasak nasıl olur, başka kural mı,
grafikleri incele, ya da hiç kural kullanma").

Sinyal: eski yüksek (sistem/yuksek.py, günün ilk sinyali, tüm gün). Giriş kuralları (hepsi aynı çıkış ızgarasıyla):
  GİR (taban)     : 11:30+ · gün ≤ 20 · 30 mumda −%5 limit (limitin %0,5 altı) · arada kırmızı ≤ 0,43
  sinyalde        : 11:30+ · gün ≤ 20 · sinyalden sonraki mumun AÇILIŞINDA al (geri çekilme yok)
  hiç kural       : saat/gün/geri çekilme YOK · sinyalden sonraki mumun açılışında al
  hiç kural +5geri: saat/gün filtresi yok, sadece −%5 limit (seçim yok)
  yarı-yarı       : 11:30+ · gün ≤ 20 · yarısı sinyalde, yarısı −%5 limitte (dolmazsa tek yarı)
  GİR + devam     : taban; 30 mumda geri çekilme gelmezse ve 30. mum kapanışı > sinyal kapanışı ve VWAP üstü
                    → 30. mum kapanışında al (10 Ara güçlü trend günleri: SPWR/AXG/XHLD hiç geri çekilmedi)
  kırılım         : 11:30+ · gün ≤ 20 · sinyalden sonra 30 mum içinde sinyal mumunun TEPESİ kırılınca (tepe fiyatından)
Çıkış: +H / −S (kapanış değil, mum dibi stop; aynı mumda stop önce) · 15:59 kapanış. Maliyet %0,7 (yarı-yarı: iki
yarı ayrı işlem, ağırlık ½). Eğitim < 2026-06-11 ≤ sınav.

    py -m backtest.yuksek_gerisiz hazirla   → sonuc/yuksek_gerisiz_onbellek.pkl
    py -m backtest.yuksek_gerisiz           → sonuc/yuksek_gerisiz.txt
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
ONBELLEK = KOK / "sonuc" / "yuksek_gerisiz_onbellek.pkl"
RAPOR = KOK / "sonuc" / "yuksek_gerisiz.txt"
SINAV = date(2026, 6, 11)
MALIYET, DOLUM_ALTI, KIRMIZI_MAX, GERI, PENCERE = 0.7, 0.5, 0.43, 5.0, 30
CIKISLAR = [(5, 8), (3, 5), (5, 5), (8, 8), (10, 10), (4, 8), (100, 8)]   # (100, 8) = hedefsiz, sadece stop + 15:59


def _kayit(x: pd.DataFrame, pc: float) -> dict | None:
    ts = x["timestamp"]
    s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    x, s = x[s < 16.0], s[s < 16.0]
    if len(x) < 40:
        return None
    dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000        # datetime64[us]
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    Y.GUNLUK_MAX = 1
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, S.gostergeler(o, h, l, c, v), pc, int(dks[0]))
    if not idx:
        return None
    i = idx[0]
    rth = s >= 9.5
    vwap = np.cumsum(np.where(rth, c * v, 0)) / np.maximum(np.cumsum(np.where(rth, v, 0)), 1e-9)
    son = slice(i, len(c))
    return {"saat": s[i], "gun": (c[i] / pc - 1) * 100, "o": o[son], "h": h[son], "l": l[son], "c": c[son],
            "vwap": vwap[son]}


def gun_isle(args) -> list[dict]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        k = _kayit(x.sort_values("timestamp"), float(onceki[sym]))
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


# ───────────────────────── giriş / çıkış ─────────────────────────
def cikis(k: dict, j: int, e: float, hedef: float, stop: float) -> float:
    """j. mumda e'den alındı; sonraki mumlardan itibaren hedef/stop (dolum mumunda sadece stop). % getiri."""
    h_, s_ = e * (1 + hedef / 100), e * (1 - stop / 100)
    o, h, l, c = k["o"], k["h"], k["l"], k["c"]
    if l[j] <= s_:
        return -stop
    for t in range(j + 1, len(c)):
        if l[t] <= s_:
            return (min(s_, o[t]) / e - 1) * 100
        if h[t] >= h_:
            return (max(h_, o[t]) / e - 1) * 100
    return (c[-1] / e - 1) * 100


def limit_dolum(k: dict) -> tuple[int, float, float | None] | None:
    lim = k["c"][0] * (1 - GERI / 100)
    son = min(len(k["c"]), 1 + PENCERE)
    for j in range(1, son):
        if k["l"][j] <= lim * (1 - DOLUM_ALTI / 100):
            ara = slice(1, j)
            kir = float((k["c"][ara] < k["o"][ara]).mean()) if j > 1 else None
            return j, min(lim, k["o"][j]), kir
    return None


def girisler(k: dict, kural: str) -> list[tuple[int, float, float]]:
    """[(mum, fiyat, ağırlık)]. Boş = işlem yok."""
    uygun = k["saat"] >= 11.5 and k["gun"] <= 20
    n = len(k["c"])
    if n < 2:
        return []
    sinyalde = [(1, k["o"][1], 1.0)]
    if kural == "hiç kural":
        return sinyalde
    d = limit_dolum(k)
    if kural == "hiç kural +5geri":
        return [(d[0], d[1], 1.0)] if d else []
    if not uygun:
        return []
    sakin = d is not None and d[2] is not None and d[2] <= KIRMIZI_MAX
    if kural == "GİR (taban)":
        return [(d[0], d[1], 1.0)] if sakin else []
    if kural == "sinyalde":
        return sinyalde
    if kural == "yarı-yarı":
        return [(1, k["o"][1], 0.5)] + ([(d[0], d[1], 0.5)] if d else [])
    if kural == "GİR + devam":
        if sakin:
            return [(d[0], d[1], 1.0)]
        if d is None and n > PENCERE and k["c"][PENCERE] > k["c"][0] and k["c"][PENCERE] > k["vwap"][PENCERE]:
            return [(PENCERE, k["c"][PENCERE], 1.0)]
        return []
    if kural == "kırılım":
        tepe = k["h"][0]
        j = next((t for t in range(1, min(n, 1 + PENCERE)) if k["h"][t] > tepe), None)
        return [(j, max(tepe, k["o"][j]), 1.0)] if j is not None else []
    raise ValueError(kural)


KURALLAR = ["GİR (taban)", "sinyalde", "hiç kural", "hiç kural +5geri", "yarı-yarı", "GİR + devam", "kırılım"]


def tablo(sinyaller: list[dict]) -> pd.DataFrame:
    out = []
    for k in sinyaller:
        for kural in KURALLAR:
            for j, e, w in girisler(k, kural):
                for hd, st in CIKISLAR:
                    out.append({"kural": kural, "cikis": f"+{hd}/−{st}" if hd < 100 else f"hedefsiz/−{st}",
                                "gun_tarih": k["gun_tarih"], "sym": k["sym"], "w": w,
                                "R": cikis(k, j, e, hd, st) - MALIYET})
    return pd.DataFrame(out)


def rapor(t: pd.DataFrame) -> str:
    gt = pd.to_datetime(t["gun_tarih"].astype(str))
    t = t.assign(sinav=gt.dt.date >= SINAV, ay=gt.dt.to_period("M"), RW=t["R"] * t["w"])
    gun_sayi = t["gun_tarih"].nunique()
    sat = []
    for (kural, cik), d in t.groupby(["kural", "cikis"], sort=False):
        ay = d.groupby("ay")["RW"].sum()
        gunluk = d.groupby("gun_tarih")["RW"].sum()
        sat.append({"kural": kural, "çıkış": cik, "işlem": round(d["w"].sum()), "günde": d["w"].sum() / gun_sayi,
                    "ort": d["RW"].sum() / d["w"].sum(), "toplam": d["RW"].sum(),
                    "eğitim": d.loc[~d.sinav, "RW"].sum() / d.loc[~d.sinav, "w"].sum(),
                    "sınav": d.loc[d.sinav, "RW"].sum() / d.loc[d.sinav, "w"].sum(),
                    "kazan%": (d["R"] > 0).mean() * 100, "artı ay": f"{(ay > 0).sum()}/{len(ay)}",
                    "zararlı gün%": (gunluk < 0).mean() * 100})
    r = pd.DataFrame(sat)
    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 250)
        print(f"eski yüksek sinyali, {gun_sayi} gün. İşlem başı NET % (maliyet %{MALIYET}). Sıralama: toplam.\n")
        print("── Her kuralın en iyi çıkışı")
        en = r.loc[r.groupby("kural")["toplam"].idxmax()].sort_values("toplam", ascending=False)
        print(en.round(2).to_string(index=False), "\n")
        print("── +5/−8 (canlı çıkış) ile hepsi")
        print(r[r["çıkış"] == "+5/−8"].sort_values("toplam", ascending=False).round(2).to_string(index=False), "\n")
        print("── Tüm ızgara")
        print(r.sort_values(["kural", "toplam"], ascending=[True, False]).round(2).to_string(index=False))
    return buf.getvalue()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "hazirla" in sys.argv[1:] or not ONBELLEK.exists():
        hazirla()
    t = tablo(pd.read_pickle(ONBELLEK))
    yazi = rapor(t)
    RAPOR.write_text(yazi, encoding="utf-8")
    print(yazi)


if __name__ == "__main__":
    main()
