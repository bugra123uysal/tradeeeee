"""'yüksek' sinyal koşullarına gösterge EKLE / ÇIKAR — 1 yıllık sınav (11 Ara 2026).

Her yapılandırma = sinyal mumunda doğru olması gereken bayrakların listesi. Günün İLK uyan mumu sinyaldir (Pine
GUNLUK_MAX=1 gibi; koşul değişince sinyal başka muma kayabilir). Sonra GİR kuralı aynen: sinyal ≥ 11:30, gün ≤ 20,
−%5 limit (%0,5 altına inmeli) 30 mum, arada kırmızı ≤ 0,43, +5/−8 kapanış stopu, 15:59 (yuksek_coklu._islem).

Yüksek bayrakları: T tetik (BB üst kesişi / ADX>25 yeni) · G gün %5–40 · M 5 mum ≥ +%2 · H MACD hist >0 artıyor ·
W kapanış > VWAP · V hacim ≥ 2× önceki 30 · B BB genişliği ≥ %3.   "@1130" = sinyal sadece 11:30 sonrası aranır.
Eğitim < 2026-06-11 ≤ sınav. Maliyet %0,7.
    py -m backtest.yuksek_gelistir [cift]     → sonuc/yuksek_gelistir[_cift].{pkl,txt}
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
from backtest import yuksek_coklu as YC  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
SINAV = date(2026, 6, 11)
MALIYET, KIRMIZI_MAX = 0.7, 0.43
TABAN = ["T", "G", "M", "H", "W", "V", "B"]

EKLER = ["rsi<70", "rsi<80", "rsi>60", "grv>=1", "grv>=3", "grv>=6", "hod", "hod97", "ema_dizi", "obv", "kijun",
         "atr>=1", "vwap<=8", "vwap<=4", "e50<=13", "gap>=5", "gap<5", "fiyat>=1", "fiyat>=2", "dolar>=2000",
         "dolar>=5000", "trend15", "yesil3", "fitil<=30", "hacim>=3", "mom>=3"]


def yapilandirmalar(cift: bool) -> dict[str, tuple[list[str], bool]]:
    if cift:  # kombi: argümanlar "-V" (çıkar), "+atr>=1" (ekle), "@" (11:30 sonrası); tüm alt kümeler
        from itertools import combinations
        ek = sys.argv[sys.argv.index("cift") + 1:]
        out = {"TABAN": (TABAN, False)}
        for k in range(1, len(ek) + 1):
            for grup in combinations(ek, k):
                liste = [x for x in TABAN if f"-{x}" not in grup] + [g[1:] for g in grup if g.startswith("+")]
                out[" ".join(grup)] = (liste, "@" in grup)
        return out
    out = {"TABAN (yüksek)": (TABAN, False), "TABAN @1130": (TABAN, True)}
    for f in TABAN:
        out[f"−{f}"] = ([x for x in TABAN if x != f], False)
    for e in EKLER:
        out[f"+{e}"] = (TABAN + [e], False)
        out[f"+{e} @1130"] = (TABAN + [e], True)
    return out


def _onceki(x: np.ndarray, k: int = 1) -> np.ndarray:
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def bayraklar(o, h, l, c, v, saat, pc, adv) -> dict[str, np.ndarray]:
    g = S.gostergeler(o, h, l, c, v)
    n = len(c)
    mid = S.sma(c, S.BB_LEN)
    with np.errstate(invalid="ignore", divide="ignore"):
        bbw = (g.bb_up - mid) * 2 / mid * 100
        vwap = np.cumsum(c * v) / np.maximum(np.cumsum(v), 1e-9)
        hist = g.macd - g.macd_sig
        bb_x = (c > g.bb_up) & (_onceki(c) <= _onceki(g.bb_up))
        adx_on = (g.adx > S.ADX_MIN) & (g.dip > g.dim)
        tetik = bb_x | (adx_on & ~np.r_[False, adx_on[:-1]])
        gun = (c / pc - 1) * 100
        mom = (c / _onceki(c, 5) - 1) * 100
        v30 = _onceki(S.sma(v, 30))
        hk = v / v30
        # yeni göstergeler
        d = np.diff(c, prepend=c[0])
        ag = S._rma(np.where(d > 0, d, 0.0), 14)
        al = S._rma(np.where(d < 0, -d, 0.0), 14)
        rsi = 100 - 100 / (1 + ag / np.maximum(al, 1e-12))
        grv = np.cumsum(v) / adv if adv and adv > 0 else np.full(n, np.nan)
        hod_once = _onceki(np.maximum.accumulate(h))
        e9, e20 = S.ema(c, 9), S.ema(c, 20)
        obv = np.cumsum(np.sign(d) * v)
        obv_e = S.ema(obv, 20)
        kij = (pd.Series(h).rolling(26).max() + pd.Series(l).rolling(26).min()).to_numpy() / 2
        rth = np.nonzero(saat >= 9.5)[0]
        gap = (o[rth[0]] / pc - 1) * 100 if len(rth) else np.nan
        dolar = _onceki(S.sma(v * c, 30))
        rng = np.maximum(h - l, 1e-12)
        fitil = (h - np.maximum(o, c)) / rng * 100
        yesil = pd.Series((c > o).astype(float)).rolling(3).sum().to_numpy()
        f = {
            "T": tetik, "G": (gun >= 5) & (gun <= 40), "M": mom >= 2, "H": (hist > 0) & (hist > _onceki(hist)),
            "W": c > vwap, "V": hk >= 2, "B": bbw >= 3,
            "rsi<70": rsi < 70, "rsi<80": rsi < 80, "rsi>60": rsi > 60,
            "grv>=1": grv >= 1, "grv>=3": grv >= 3, "grv>=6": grv >= 6,
            "hod": c > hod_once, "hod97": c >= 0.97 * hod_once,
            "ema_dizi": (c > e9) & (e9 > e20) & (e20 > g.e50), "obv": obv > obv_e, "kijun": c > kij,
            "atr>=1": g.atr / c * 100 >= 1, "vwap<=8": c / vwap - 1 <= 0.08, "vwap<=4": c / vwap - 1 <= 0.04,
            "e50<=13": c / g.e50 - 1 <= 0.13,
            "gap>=5": np.full(n, gap >= 5), "gap<5": np.full(n, gap < 5),
            "fiyat>=1": c >= 1, "fiyat>=2": c >= 2, "dolar>=2000": dolar >= 2000, "dolar>=5000": dolar >= 5000,
            "trend15": c > _onceki(c, 15), "yesil3": yesil >= 2, "fitil<=30": fitil <= 30,
            "hacim>=3": hk >= 3, "mom>=3": mom >= 3,
        }
    gecerli = np.arange(n) >= 31
    return {k: np.nan_to_num(np.asarray(x, bool) if x.dtype == bool else x, nan=0).astype(bool) & gecerli
            for k, x in f.items()}, gun


def gun_isle(args) -> list[dict]:
    gun_t, tablo, yap = args
    d = pd.read_pickle(VERI / "dk" / f"{gun_t}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(tablo.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        ts = x["timestamp"]
        saat = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        x, saat = x[saat < 16.0], saat[saat < 16.0]
        if len(x) < 40:
            continue
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v = x["volume"].to_numpy(float)
        t = tablo.loc[sym]
        fl, gun = bayraklar(o, h, l, c, v, saat, float(t["prev_close"]), float(t["adv20"]))
        ogle = saat >= 11.5
        for ad, (liste, sadece_ogle) in yap.items():
            m = np.logical_and.reduce([fl[k] for k in liste])
            if sadece_ogle:
                m = m & ogle
            if not m.any():
                continue
            i = int(np.argmax(m))
            if saat[i] < 11.5 or gun[i] > 20:
                continue
            r = YC._islem(o, h, l, c, saat, i)
            if r is None or r["kirmizi"] is None or r["kirmizi"] > KIRMIZI_MAX:
                continue
            out.append({"yap": ad, "gun_tarih": gun_t, "sym": sym, "saat": saat[i], "R": r["r"] - MALIYET})
    return out


def rapor(t: pd.DataFrame, yap: dict, dosya: Path) -> None:
    t = t.assign(sinav=pd.to_datetime(t.gun_tarih.astype(str)).dt.date >= SINAV,
                 ay=pd.to_datetime(t.gun_tarih.astype(str)).dt.to_period("M"))
    sat = []
    for ad in yap:
        d = t[t.yap == ad]
        if d.empty:
            continue
        ay = d.groupby("ay").R.mean()
        sat.append({"yapılandırma": ad, "işlem": len(d), "ort": d.R.mean(), "toplam": d.R.sum(),
                    "eğitim": d.R[~d.sinav].mean(), "sınav": d.R[d.sinav].mean(),
                    "eğt top": d.R[~d.sinav].sum(), "snv top": d.R[d.sinav].sum(),
                    "kazan%": (d.R > 0).mean() * 100, "artı ay": f"{(ay > 0).sum()}/{len(ay)}"})
    r = pd.DataFrame(sat).set_index("yapılandırma")
    taban = r.iloc[0]
    r["Δtoplam"] = r.toplam - taban.toplam
    r["iki dönem+"] = (r["eğt top"] > taban["eğt top"]) & (r["snv top"] > taban["snv top"])
    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 250)
        print("GİR sonuçları (sinyal kuralı değişir, GİR seçimi aynı). 'iki dönem+' = eğitim VE sınav toplamı tabandan iyi\n")
        print(r.round(2).sort_values("toplam", ascending=False).to_string())
    dosya.write_text(buf.getvalue(), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(buf.getvalue())


def main() -> None:
    cift = "cift" in sys.argv[1:]
    ad = "yuksek_gelistir_cift" if cift else "yuksek_gelistir"
    yap = yapilandirmalar(cift)
    g = pd.read_pickle(VERI / "gunluk.pkl").sort_values(["symbol", "day"])
    g["adv20"] = g.groupby("symbol", observed=True)["volume"].transform(lambda s: s.shift(1).rolling(20, 5).mean())
    gd = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = []
    for p in sorted((VERI / "dk").glob("*.pkl")):
        gun = date.fromisoformat(p.stem)
        isler.append((gun, gd[gd["day"] == gun].drop_duplicates("symbol").set_index("symbol")[["prev_close", "adv20"]],
                      yap))
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 50 == 0:
                print(f"{n}/{len(isler)}", flush=True)
    t = pd.DataFrame(out)
    t.to_pickle(KOK / "sonuc" / f"{ad}.pkl")
    rapor(t, yap, KOK / "sonuc" / f"{ad}.txt")


if __name__ == "__main__":
    main()
