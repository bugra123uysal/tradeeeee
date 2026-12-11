"""Desktop/ekle.txt'teki "YUKSEK v2 - Early Momentum Day Trader" Pine scriptinin 1 yıllık sınavı (10 Ara 2026).

Pine'ın Python kopyası (1 dk, process_orders_on_close=true):
  aday   : fiyat 1–30 $ · gün %1–25 · RVOL ≥1,5 (hacim / önceki 30 mum ort.) · ort. dk dolar hacmi ≥5000 $ ·
           5 mum ivme ≥%0,5 · kapanmış 5 dk mumunda close>EMA20 ve EMA9>EMA20 (açıksa) · kapanış > VWAP(hlc3)
  sinyal : aday + close>EMA9>EMA20 + MACD hist>0 ve artıyor + BB genişliği ≥%1 +
           (10 mum tepesini yukarı kesme VEYA ADX≥18 & +DI>−DI yeni başlıyor) · 09:30–15:55 · günde ≤3 · pozisyon/emir yok
  giriş  : "ATR geri çekilme" = kapanış − 0,5 ATR limit, 10 mum bekler · "kırılım" = sinyal kapanışı
  çıkış  : stop = giriş − 1,5 ATR(dolum mumu) · hedef = giriş + 3 ATR (2R) · 15:55 kapanışta kapat
           (emirler dolum mumundan SONRA geçerli; aynı mumda stop+hedef → stop sayılır)
Dolum: limitte "dokunma" (low < limit) TV gibi; "sıkı" = limitin %0,5 altına inmeli (eski yüksek testindeki kural).

Yanlılık: dk verisi (data_tam/dk) sadece gün içinde +%5'e değen hisseleri içerir → sinyal anında gün < %5 olan
işlemler İYİMSER (hissenin sonra yükseleceği biliniyor). Adil karşılaştırma: sinyalde gün ≥ %5 (`kapsam`).
Eski yüksek aynı koşuda yeniden hesaplanır (pine_karsilastir.yuksek ile aynı) + sinyal sonrası tepe (MFE).
Maliyet %0,7 gidiş-dönüş.   py -m backtest.yuksek_v2  → sonuc/yuksek_v2.{pkl,txt}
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
from backtest import yuksek_coklu as YC  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
CIKTI = KOK / "sonuc" / "yuksek_v2.pkl"
RAPOR = KOK / "sonuc" / "yuksek_v2.txt"
SINAV = date(2026, 6, 11)
MALIYET = 0.7
KAPSAM_GUN = 5.0
SIKI_DOLUM = 0.5

# Pine varsayılanları
GUN_MIN, GUN_MAX, FIYAT_MIN, FIYAT_MAX = 1.0, 25.0, 1.0, 30.0
MOM_LEN, MOM_MIN, RVOL_MIN, VOL_LEN, DOLAR_MIN = 5, 0.5, 1.5, 30, 5000.0
KIRILIM_LEN, ADX_LEN, ADX_MIN, BBW_MIN = 10, 14, 18.0, 1.0
GERI_ATR, BEKLE, STOP_ATR, RR, GUNLUK_MAX = 0.5, 10, 1.5, 2.0, 3
SEANS_BAS, SEANS_SON = 9 * 60 + 30, 15 * 60 + 55

VARYANTLAR = [  # (ad, 5dk teyit, giriş, dolum)
    ("B  V2 · 5dk kapalı · ATR geri", False, "geri", "dokunma"),
    ("C  V2 · 5dk açık · ATR geri", True, "geri", "dokunma"),
    ("C' V2 · 5dk açık · ATR geri (sıkı dolum)", True, "geri", "sıkı"),
    ("D  V2 · 5dk açık · kırılımda giriş", True, "kirilim", "-"),
    ("D' V2 · 5dk kapalı · kırılımda giriş", False, "kirilim", "-"),
]


def _onceki(x: np.ndarray, k: int = 1) -> np.ndarray:
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def bes_dk_trend(ts: pd.Series, c: np.ndarray) -> np.ndarray:
    """Her 1 dk mum için KAPANMIŞ önceki 5 dk mumunda close>EMA20 ve EMA9>EMA20 (Pine f()[1], lookahead_on)."""
    kova = ts.dt.floor("5min").to_numpy()
    seri = pd.Series(c).groupby(kova).last()
    c5 = seri.to_numpy(float)
    e9, e20 = S.ema(c5, 9), S.ema(c5, 20)
    with np.errstate(invalid="ignore"):
        bull = (c5 > e20) & (e9 > e20)
    poz = np.searchsorted(seri.index.to_numpy(), kova)
    onceki = np.where(poz >= 1, bull[np.maximum(poz - 1, 0)], False)
    return onceki.astype(bool)


def gostergeler(x: pd.DataFrame, pc: float) -> dict:
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    ts = x["timestamp"]
    dk = (ts.dt.hour * 60 + ts.dt.minute).to_numpy()
    e9, e20 = S.ema(c, 9), S.ema(c, 20)
    cs = pd.Series(c)
    mid = cs.rolling(20).mean().to_numpy()
    sd = cs.rolling(20).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bbw = np.where(mid != 0, 4 * sd / mid * 100, 0.0)
        dip, dim, adx, atr = S.dmi(h, l, c, ADX_LEN)
        macd = S.ema(c, 12) - S.ema(c, 26)
        hist = macd - S.ema(np.nan_to_num(macd, nan=0.0), 9)
        hlc3 = (h + l + c) / 3
        vwap = np.cumsum(hlc3 * v) / np.maximum(np.cumsum(v), 1e-9)
        ort_v = _onceki(S.sma(v, VOL_LEN))
        rvol = np.where(ort_v > 0, v / ort_v, 0.0)
        ort_dolar = _onceki(S.sma(v * c, VOL_LEN))
        gun = (c / pc - 1) * 100
        mom = (c / _onceki(c, MOM_LEN) - 1) * 100
        tepe = _onceki(pd.Series(h).rolling(KIRILIM_LEN).max().to_numpy())
        kirilim = (c > tepe) & (_onceki(c) <= _onceki(tepe))
        adx_ok = (adx >= ADX_MIN) & (dip > dim)
        mom_bas = adx_ok & ~np.r_[False, adx_ok[:-1]]
        ortak = ((c >= FIYAT_MIN) & (c <= FIYAT_MAX) & (gun >= GUN_MIN) & (gun <= GUN_MAX) & (rvol >= RVOL_MIN)
                 & (v > 0) & (ort_dolar >= DOLAR_MIN) & (mom >= MOM_MIN) & (c > vwap)
                 & (c > e9) & (e9 > e20) & (hist > 0) & (hist > _onceki(hist)) & (bbw >= BBW_MIN)
                 & (kirilim | mom_bas) & (dk >= SEANS_BAS) & (dk < SEANS_SON))
    return {"o": o, "h": h, "l": l, "c": c, "dk": dk, "atr": atr, "gun": gun, "ortak": ortak,
            "bull5": bes_dk_trend(ts, c), "ort_dolar": ort_dolar}


def _cikis(g: dict, j: int, e: float, atr: float) -> tuple[int, float, str]:
    o, h, l, c, dk = g["o"], g["h"], g["l"], g["c"], g["dk"]
    if dk[j] >= SEANS_SON:
        return j, c[j], "SEANS"
    risk = atr * STOP_ATR
    stop, hedef = e - risk, e + risk * RR
    for t in range(j + 1, len(c)):
        if l[t] <= stop:
            return t, min(stop, o[t]), "STOP"
        if h[t] >= hedef:
            return t, max(hedef, o[t]), "HEDEF"
        if dk[t] >= SEANS_SON:
            return t, c[t], "SEANS"
    return len(c) - 1, c[-1], "SON MUM"


def v2_islemler(g: dict, bes5: bool, giris: str, dolum: str) -> list[dict]:
    sinyal = g["ortak"] & (g["bull5"] if bes5 else True)
    c, l, o, atr = g["c"], g["l"], g["o"], g["atr"]
    out, i, say, n = [], 0, 0, len(c)
    while i < n and say < GUNLUK_MAX:
        if not sinyal[i] or not np.isfinite(atr[i]):
            i += 1
            continue
        say += 1
        tepe = float(np.max(g["h"][i + 1:])) if i + 1 < n else c[i]
        rec = {"saat": g["dk"][i] / 60, "gun": g["gun"][i], "sinyal_c": c[i], "mfe": (tepe / c[i] - 1) * 100,
               "ort_dolar": g["ort_dolar"][i]}
        if giris == "kirilim":
            j, e = i, c[i]
        else:
            lim = c[i] - atr[i] * GERI_ATR
            esik = lim * (1 - SIKI_DOLUM / 100) if dolum == "sıkı" else lim
            j = next((t for t in range(i + 1, min(n, i + 1 + BEKLE))
                      if (l[t] <= esik if dolum == "sıkı" else l[t] < lim)), None)
            if j is None:
                out.append(rec | {"doldu": False})
                i += BEKLE + 1
                continue
            e = min(lim, o[j])
        k, cik, neden = _cikis(g, j, e, atr[j])
        out.append(rec | {"doldu": True, "giris": e, "r": (cik / e - 1) * 100, "neden": neden})
        i = k + 1
    return out


def yuksek_eski(x: pd.DataFrame, pc: float) -> list[dict]:
    """pine_karsilastir.yuksek ile aynı + sinyal sonrası tepe (MFE)."""
    s_all = (x["timestamp"].dt.hour + x["timestamp"].dt.minute / 60).to_numpy()
    x = x[s_all < 16.0]
    if len(x) < 40:
        return []
    s = (x["timestamp"].dt.hour + x["timestamp"].dt.minute / 60).to_numpy()
    dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000_000
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    Y.GUNLUK_MAX = 1
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, S.gostergeler(o, h, l, c, v), pc, int(dks[0]))
    if not idx:
        return []
    i = idx[0]
    gun = (c[i] / pc - 1) * 100
    tepe = float(np.max(h[i + 1:])) if i + 1 < len(c) else c[i]
    rec = {"saat": s[i], "gun": gun, "sinyal_c": c[i], "mfe": (tepe / c[i] - 1) * 100,
           "ort_dolar": float(v[max(0, i - 30):i].mean() * c[i])}
    r = YC._islem(o, h, l, c, s, i)
    if r is None:
        return [rec | {"doldu": False, "gir": False}]
    gir = s[i] >= 11.5 and gun <= 20 and r["kirmizi"] is not None and r["kirmizi"] <= 0.43
    return [rec | {"doldu": True, "r": r["r"], "gir": gir}]


def gun_isle(args) -> list[dict]:
    gun, pcs = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(pcs.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        x = x.sort_values("timestamp")
        x = x[x["timestamp"].dt.hour < 16]
        if len(x) < 60:
            continue
        pc = float(pcs[sym])
        satir = [("A  eski yüksek", r) for r in yuksek_eski(x, pc)]
        g = gostergeler(x, pc)
        if g["ortak"].any():
            for ad, b5, gr, dl in VARYANTLAR:
                satir += [(ad, r) for r in v2_islemler(g, b5, gr, dl)]
        out += [{"sistem": ad, "gun_tarih": gun, "sym": sym, **r} for ad, r in satir]
    return out


# ───────────────────────── rapor ─────────────────────────
def _dd(r: pd.Series, poz: float = 0.10) -> float:
    eq = np.cumprod(1 + r.to_numpy() * poz / 100)
    return float((eq / np.maximum.accumulate(eq) - 1).min() * 100)


def ozet(t: pd.DataFrame, gun_sayisi: int) -> pd.Series:
    d = t[t.doldu]
    R = d.R
    ay = d.groupby(pd.to_datetime(d.gun_tarih.astype(str)).dt.to_period("M")).R.mean()
    return pd.Series({
        "sinyal/gün": len(t) / gun_sayisi, "işlem": len(d), "dolum %": t.doldu.mean() * 100,
        "net ort": R.mean(), "eğitim": R[~d.sinav].mean(), "sınav": R[d.sinav].mean(),
        "kazan %": (R > 0).mean() * 100, "KF": R[R > 0].sum() / max(-R[R < 0].sum(), 1e-9),
        "artı ay": f"{(ay > 0).sum()}/{len(ay)}", "en kötü %1": R.quantile(0.01),
        "düşüş %10poz": _dd(d.sort_values(["gun_tarih", "saat"]).R),
        "+%10 koştu": (t.mfe >= 10).mean() * 100, "+%20": (t.mfe >= 20).mean() * 100,
        "+%30": (t.mfe >= 30).mean() * 100})


def rapor(t: pd.DataFrame) -> None:
    gun_sayisi = t.gun_tarih.nunique()
    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        print(f"{gun_sayisi} gün · maliyet %{MALIYET} · eğitim < {SINAV} ≤ sınav · "
              f"'+%10 koştu' = sinyal kapanışından gün sonuna kadar tepe (tüm sinyaller)\n")
        sat = {}
        a = t[t.sistem.str.startswith("A")]
        sat["A  eski yüksek (ham)"] = ozet(a, gun_sayisi)
        sat["A  eski yüksek → GİR"] = ozet(a[a.gir.fillna(False).astype(bool)], gun_sayisi)
        for ad, *_ in VARYANTLAR:
            v = t[t.sistem == ad]
            sat[ad + " · gün≥5 (adil)"] = ozet(v[v.gun >= KAPSAM_GUN], gun_sayisi)
        print("ADİL KARŞILAŞTIRMA (sinyal anında gün ≥ %5)")
        print(pd.DataFrame(sat).T.round(2).to_string())
        print("\nV2 gün %1–5 sinyalleri — YANLI/İYİMSER (veride sadece sonradan +%5'e değenler var):")
        yan = {ad: ozet(t[(t.sistem == ad) & (t.gun < KAPSAM_GUN)], gun_sayisi) for ad, *_ in VARYANTLAR}
        print(pd.DataFrame(yan).T.round(2).to_string())
        print("\nV2 (C) saat dilimi · gün≥5, dolan:")
        c = t[(t.sistem == VARYANTLAR[1][0]) & (t.gun >= KAPSAM_GUN) & t.doldu]
        print(c.groupby(pd.cut(c.saat, [9.5, 10.5, 11.5, 13, 14.5, 16])).R.agg(["count", "mean"]).round(2).to_string())
        print("\nV2 (C) çıkış nedenleri:")
        print(c.groupby("neden").R.agg(["count", "mean"]).round(2).to_string())
        print("\nAynı hisse-gün: V2 (C) sinyali olan günlerde eski GİR var mı?")
        gk = set(map(tuple, a[a.gir.fillna(False).astype(bool)][["gun_tarih", "sym"]].to_numpy()))
        c["gir_gunu"] = [(g, s) in gk for g, s in c[["gun_tarih", "sym"]].to_numpy()]
        print(c.groupby("gir_gunu").R.agg(["count", "mean"]).round(2).to_string())
    RAPOR.write_text(buf.getvalue(), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(buf.getvalue())


def main() -> None:
    if "rapor" in sys.argv[1:]:
        rapor(pd.read_pickle(CIKTI))
        return
    g = pd.read_pickle(VERI / "gunluk.pkl")
    gd = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = []
    for p in sorted((VERI / "dk").glob("*.pkl")):
        gun = date.fromisoformat(p.stem)
        isler.append((gun, gd[gd["day"] == gun].drop_duplicates("symbol").set_index("symbol")["prev_close"]))
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 25 == 0:
                print(f"{n}/{len(isler)} · {len(out)}", flush=True)
    t = pd.DataFrame(out)
    t["R"] = t["r"] - MALIYET
    t["sinav"] = pd.to_datetime(t["gun_tarih"].astype(str)).dt.date >= SINAV
    t.to_pickle(CIKTI)
    rapor(t)


if __name__ == "__main__":
    main()
