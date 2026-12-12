"""TradingView 'V Dönüşü' Pine stratejisinin (12 Ara 2026) 1 yıllık tüm piyasada birebir testi.

Pine'daki kural (5 dk, genişletilmiş seans):
  gün dibinden HOD'a ≥ +%50 · HOD'dan geri çekilme dibi %20–50 · fiyat dibin < %3 üstünde,
  dip 1–24 mum önce, HOD 2–72 mum önce, kapanış ≥ HOD öncesi gün dibi
  + dönüş mumu (yeşil & önceki tepe üstü | W%R −80 yukarı | WaveTrend < −30 yukarı | BB alt banttan içeri)
  giriş sinyal mumunun kapanışında; hedef +%15, stop −%8, 48 mum, 19:55 kapat; günde 1 işlem.

Script'in kendi testi 113 elle seçilmiş oynak hissede yapılmış (seçim yanlılığı); burada seçimsiz
data_tam (252 gün, tüm hisseler) kullanılır.

Çalıştır:  py -m backtest.v_donus_pine
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

KOK = os.path.dirname(os.path.abspath(__file__))
DK_DIR = os.path.join(KOK, "data_tam", "dk")
CIKTI = os.path.join(KOK, "sonuc", "v_donus_pine.txt")
ONBELLEK = os.path.join(KOK, "sonuc", "v_donus_pine.pkl")
BOLUM = "2026-06-11"

RUN_MIN, PB_MIN, PB_MAX, NEAR, LOW_MAX, HOD_MAX = 0.50, 0.20, 0.50, 0.03, 24, 72
TP, SL, MAX_BARS, EOD = 0.15, 0.08, 48, 19 * 60 + 55


def bes_dk(g: pd.DataFrame) -> pd.DataFrame:
    t = g.timestamp
    dk = t.dt.hour * 60 + t.dt.minute
    b = (dk // 5) * 5
    return (g.assign(b=b).groupby("b")
            .agg(o=("open", "first"), h=("high", "max"), l=("low", "min"), c=("close", "last"), v=("volume", "sum"))
            .reset_index())


def ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def gostergeler(h, l, c):
    s_h, s_l, s_c = pd.Series(h), pd.Series(l), pd.Series(c)
    hh, ll = s_h.rolling(14, min_periods=1).max().to_numpy(), s_l.rolling(14, min_periods=1).min().to_numpy()
    wr = np.where(hh != ll, (hh - c) / np.where(hh != ll, hh - ll, 1) * -100, -50)
    ap = (h + l + c) / 3
    esa = ema(ap, 10)
    d = ema(np.abs(ap - esa), 10)
    ci = (ap - esa) / np.where(d > 0, 0.015 * d, np.nan)
    wt1 = ema(np.nan_to_num(ci), 21)
    wt2 = pd.Series(wt1).rolling(4, min_periods=1).mean().to_numpy()
    m = s_c.rolling(20).mean()
    bbl = (m - 2 * s_c.rolling(20).std(ddof=0)).to_numpy()
    return wr, wt1, wt2, bbl


def sinyal_bul(x: pd.DataFrame, tetiksiz: bool = False) -> int | None:
    """Pine'ın gün içi durum makinesi; ilk sinyal mumunun indeksini döndürür."""
    o, h, l, c = (x[k].to_numpy(float) for k in "ohlc")
    dk = x.b.to_numpy()
    wr, wt1, wt2, bbl = gostergeler(h, l, c)
    H, hi, L0, run_mn, pl, plb = h[0], 0, l[0], l[0], np.nan, -1
    for i in range(1, len(c)):
        if i > hi and (np.isnan(pl) or l[i] < pl):
            pl, plb = l[i], i
        run = H / L0 - 1
        since = i - hi
        if not np.isnan(pl) and dk[i] < EOD:
            pb = 1 - pl / H
            up = c[i] / pl - 1
            bs = i - plb
            kalip = (run >= RUN_MIN and 2 <= since <= HOD_MAX and PB_MIN <= pb < PB_MAX
                     and 0 <= up < NEAR and 1 <= bs <= LOW_MAX and c[i] >= L0)
            if kalip:
                tet = tetiksiz or (c[i] > o[i] and c[i] > h[i - 1]) or (wr[i] > -80 and wr[i - 1] <= -80) \
                    or (wt1[i] > wt2[i] and wt1[i - 1] <= wt2[i - 1] and wt1[i - 1] < -30) \
                    or (l[i - 1] <= bbl[i - 1] and c[i] > bbl[i])
                if tet:
                    return i
        if h[i] > H:
            H, hi, L0, pl, plb = h[i], i, min(run_mn, l[i]), np.nan, -1
        run_mn = min(run_mn, l[i])
    return None


def islem(x: pd.DataFrame, i: int, e: float | None = None) -> dict:
    """Giriş i. mum kapanışı (ya da verilen e fiyatı, i. mumdan sonra); +%15 limit / −%8 stop
    (aynı mumda ikisi: stop önce), 48 mum, 19:55."""
    o, h, l, c = (x[k].to_numpy(float) for k in "ohlc")
    dk = x.b.to_numpy()
    e = c[i] if e is None else e
    tp, sl = e * (1 + TP), e * (1 - SL)
    for j in range(i + 1, len(c)):
        if l[j] <= sl:
            return dict(cik=min(o[j], sl), neden="STOP", sure=j - i)
        if h[j] >= tp:
            return dict(cik=max(o[j], tp), neden="HEDEF", sure=j - i)
        if j - i >= MAX_BARS:
            return dict(cik=c[j], neden="SÜRE", sure=j - i)
        if dk[j] >= EOD:
            return dict(cik=c[j], neden="GÜN SONU", sure=j - i)
    return dict(cik=c[-1], neden="VERİ SONU", sure=len(c) - 1 - i)


def tara() -> pd.DataFrame:
    satir = []
    for f in sorted(glob.glob(os.path.join(DK_DIR, "*.pkl"))):
        gun = os.path.basename(f)[:10]
        d = pd.read_pickle(f)
        oz = d.groupby("symbol").agg(hmax=("high", "max"), lmin=("low", "min"))
        aday = oz.index[oz.hmax / oz.lmin >= 1 + RUN_MIN]
        for sym, g in d[d.symbol.isin(aday)].groupby("symbol"):
            x = bes_dk(g.sort_values("timestamp"))
            if len(x) < 10:
                continue
            for tetiksiz in (False, True):
                i = sinyal_bul(x, tetiksiz)
                if i is None:
                    continue
                dolar = float((x.c * x.v).iloc[max(0, i - 6):i + 1].sum())
                ortak = dict(gun=gun, sym=sym, tetiksiz=tetiksiz, saat=int(x.b.iloc[i]), dolar30=dolar)
                satir.append(dict(ortak, giris_turu="kapanış", giris=float(x.c.iloc[i]), **islem(x, i)))
                if not tetiksiz and i + 1 < len(x) and x.b.iloc[i + 1] - x.b.iloc[i] <= 10:
                    e = float(x.o.iloc[i + 1])
                    satir.append(dict(ortak, giris_turu="sonraki açılış", giris=e, **islem(x, i, e)))
        print(gun, len(satir), file=sys.stderr)
    return pd.DataFrame(satir)


def ozet(t: pd.DataFrame, mal: float) -> str:
    if t.empty:
        return "işlem yok"
    g = (t.cik / t.giris - 1) * 100 - mal * 100
    tr, te = g[t.gun < BOLUM], g[t.gun >= BOLUM]
    ay = g.groupby(t.gun.str[:7]).mean()
    kz, kp = g[g > 0].sum(), -g[g < 0].sum()
    return (f"n={len(g):4d}  ort {g.mean():+.2f}  medyan {g.median():+.2f}  kazanan %{(g > 0).mean() * 100:.0f}  "
            f"PF {kz / kp if kp else np.inf:.2f}  eğitim {tr.mean():+.2f} ({len(tr)})  sınav {te.mean():+.2f} ({len(te)})  "
            f"artı ay {(ay > 0).sum()}/{len(ay)}")


def rapor(A: pd.DataFrame) -> str:
    out = ["V Dönüşü (TradingView Pine, 12 Ara) — 1 yıl seçimsiz tüm piyasa, 5 dk, 04:00–20:00", ""]
    for tetiksiz, ad in ((False, "PINE KURALI (dönüş mumu ile)"), (True, "tetik beklemeden (sadece kalıp)")):
        t = A[(A.tetiksiz == tetiksiz) & (A.giris_turu == "kapanış")]
        out.append(f"── {ad}")
        for mal in (0.006, 0.007, 0.010):
            out.append(f"  maliyet %{mal * 100:.1f}: {ozet(t, mal)}")
        if tetiksiz:
            out.append("")
            continue
        out.append("  çıkış: " + ", ".join(f"{k} {v}" for k, v in t.neden.value_counts().items()))
        seans = t.saat.between(9 * 60 + 30, 15 * 60 + 55)
        out.append(f"  normal seans      : {ozet(t[seans], 0.007)}")
        out.append(f"  premarket/after   : {ozet(t[~seans], 0.007)}")
        for ad2, m in (("<100k$ (son 35 dk)", t.dolar30 < 1e5), ("100k–1M$", t.dolar30.between(1e5, 1e6)),
                       ("1M$+", t.dolar30 > 1e6)):
            out.append(f"  {ad2:18s}: {ozet(t[m], 0.007)}")
        for ad2, m in (("<1$", t.giris < 1), ("1–5$", t.giris.between(1, 5)), ("5$+", t.giris > 5)):
            out.append(f"  fiyat {ad2:12s}: {ozet(t[m], 0.007)}")
        g = ((t.cik / t.giris - 1) * 100 - 0.7).sort_values()
        out.append(f"  en iyi %2 hariç   : ort {g.iloc[:int(len(g) * 0.98)].mean():+.2f}")
        hisse = ~t.sym.str.match(r".{4,}[WU]$|.*\\.")
        out.append(f"  warrant/unit hariç: {ozet(t[hisse], 0.007)}")
        s2 = A[(~A.tetiksiz) & (A.giris_turu == "sonraki açılış")]
        out.append(f"  SONRAKİ MUM AÇILIŞINDA GİRİŞ (canlıda alarmla gerçekçi):")
        out.append(f"    tümü            : {ozet(s2, 0.007)}")
        for ad2, m in (("<100k$", s2.dolar30 < 1e5), ("100k–1M$", s2.dolar30.between(1e5, 1e6)), ("1M$+", s2.dolar30 > 1e6)):
            out.append(f"    {ad2:16s}: {ozet(s2[m], 0.007)}")
        out.append(f"    1M$+ ve 1$+     : {ozet(s2[(s2.dolar30 > 1e6) & (s2.giris >= 1)], 0.007)}")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    if os.path.exists(ONBELLEK) and "yeniden" not in sys.argv:
        A = pd.read_pickle(ONBELLEK)
    else:
        A = tara()
        A.to_pickle(ONBELLEK)
    metin = rapor(A)
    with open(CIKTI, "w", encoding="utf-8") as fh:
        fh.write(metin + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(metin)
