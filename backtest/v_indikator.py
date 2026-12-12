"""V dönüşünde indikatörler işe yarar mı? (12 Ara 2026, kullanıcı isteği)

Kullanıcı: "MACD'yi aç; V yaptığında mavi (MACD) sarının (sinyal) altına düşüp geri dönüyor mu, yoksa hiç altına
inmeden mavi yükseliyor mu? Favorilerdeki bütün indikatörleri incele, iyi belirti varsa birleştirerek kullanalım."

Grafik 5 dk (kullanıcının grafiği) → 1 dk veriden 5 dk mum (04:00–15:59, göstergeler premarket'ten ısınır).
Olay (DALGA): gün tepesi ≥ %20 olan hisse-günde, seansta (09:35–15:00) her yeni tepe kapanışından sonra kapanış
tepe × (1 − %10)'un altına ilk indiği mum = t0 (düşüş anı). Tepe geri alınırsa (tam V) dalga kapanır, yenisi başlar.
Sonuç: tam_v = 15:59'a kadar kapanış eski tepeye döner mi.

İki soru:
  A) DURUM (t0'da bilinen): ör. 'macd_kesti' = tepeden t0'a kadar MACD sinyalin altına indi mi. Bu durumdaki
     dalgalarda V oranı ve t0'dan sonraki mumun açılışında almak.
  B) TETİK (t0'dan sonra, dalga açıkken, en geç 60 dk / 15:00): ilk tetik mumundan sonraki mumun açılışında al.
     ör. 'macd_yukari_kes', 'macd_kesmeden_don' (mavi hiç sarının altına inmeden yükselmeye başlar).
  Kombinasyon: B tetiği × A durumu, A × A çiftleri.
Çıkış: s8/tepe (stop −8 mum dibi, hedef eski tepe) · s8/+10 · dip/tepe (stop: o ana kadarki dalga dibinin %1 altı).
5 dk mumda stop önce (temkinli). Maliyet 0,7. Eğitim < 2026-06-11 ≤ sınav. Çok varyant → eğitim VE sınav artı +
likit (son 30 dk ≥ 1M$) ayrı bakılır.

    py -m backtest.v_indikator          (hesap + rapor)
    py -m backtest.v_indikator rapor    (sadece rapor, önbellekten)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
RAPOR = KOK / "sonuc" / "v_indikator.txt"
ONB = KOK / "sonuc" / "v_indikator.pkl"
SINAV = "2026-06-11"
MALIYET = 0.7
G_MIN, D = 20.0, 10.0
BAS, SON_OLAY, KAPANIS = 9 * 60 + 35, 15 * 60, 15 * 60 + 55     # 5 dk mum BAŞLANGIÇ dakikaları
TETIK_PENCERE = 12                                              # 12 mum = 60 dk
SEKME = (10, 20, 25, 35)                                        # dipten % yükseliş hedefleri (yarım V)


# ───────────────────────── gösterge yardımcıları ─────────────────────────
def ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2 / (n + 1)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = a * x[i] + (1 - a) * y[i - 1]
    return y


def rma(x: np.ndarray, n: int) -> np.ndarray:
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = (x[i] + (n - 1) * y[i - 1]) / n
    return y


def sma(x: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(x).rolling(n, min_periods=1).mean()
    return s.to_numpy()


def roll(x: np.ndarray, n: int, f: str) -> np.ndarray:
    r = pd.Series(x).rolling(n, min_periods=1)
    return getattr(r, f)().to_numpy()


def onc(x: np.ndarray, k: int = 1) -> np.ndarray:
    y = np.empty_like(x)
    y[:k] = x[0]
    y[k:] = x[:-k]
    return y


def rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up, dn = rma(np.maximum(d, 0), n), rma(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + up / np.maximum(dn, 1e-12))


def stoch(c, h, l, n=14, k=3, dd=3):
    lo, hi = roll(l, n, "min"), roll(h, n, "max")
    raw = (c - lo) / np.maximum(hi - lo, 1e-12) * 100
    kk = sma(raw, k)
    return kk, sma(kk, dd)


def atr(h, l, c, n=14):
    tr = np.maximum(h - l, np.maximum(abs(h - onc(c)), abs(l - onc(c))))
    return rma(tr, n)


def dmi(h, l, c, n=14):
    up, dn = h - onc(h), onc(l) - l
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = rma(np.maximum(h - l, np.maximum(abs(h - onc(c)), abs(l - onc(c)))), n)
    pdi, mdi = 100 * rma(pdm, n) / np.maximum(tr, 1e-12), 100 * rma(mdm, n) / np.maximum(tr, 1e-12)
    dx = 100 * abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12)
    return pdi, mdi, rma(dx, n)


def psar(h, l, af0=0.02, afm=0.2):
    n = len(h)
    yukari = np.ones(n, bool)
    sar, ep, af, up = l[0], h[0], af0, True
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[max(i - 2, 0)])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], af0
            elif h[i] > ep:
                ep, af = h[i], min(af + af0, afm)
        else:
            sar = max(sar, h[i - 1], h[max(i - 2, 0)])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], af0
            elif l[i] < ep:
                ep, af = l[i], min(af + af0, afm)
        yukari[i] = up
    return yukari


def supertrend(h, l, c, n=10, m=3.0):
    a = atr(h, l, c, n)
    hl2 = (h + l) / 2
    ub, lb = hl2 + m * a, hl2 - m * a
    yon = np.ones(len(c), bool)
    fu, fl = ub.copy(), lb.copy()
    for i in range(1, len(c)):
        fu[i] = ub[i] if ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1] else fu[i - 1]
        fl[i] = lb[i] if lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1] else fl[i - 1]
        yon[i] = True if c[i] > fu[i - 1] else False if c[i] < fl[i - 1] else yon[i - 1]
    return yon


def utbot(h, l, c, key=1.0, n=10):
    nl = key * atr(h, l, c, n)
    ts = np.empty_like(c)
    ts[0] = c[0]
    for i in range(1, len(c)):
        p = ts[i - 1]
        if c[i] > p and c[i - 1] > p:
            ts[i] = max(p, c[i] - nl[i])
        elif c[i] < p and c[i - 1] < p:
            ts[i] = min(p, c[i] + nl[i])
        elif c[i] > p:
            ts[i] = c[i] - nl[i]
        else:
            ts[i] = c[i] + nl[i]
    return c > ts


def kama(c, n=10, f=2, s=30):
    ch = abs(c - onc(c, n))
    vol = roll(abs(np.diff(c, prepend=c[0])), n, "sum")
    er = ch / np.maximum(vol, 1e-12)
    sc = (er * (2 / (f + 1) - 2 / (s + 1)) + 2 / (s + 1)) ** 2
    y = np.empty_like(c)
    y[0] = c[0]
    for i in range(1, len(c)):
        y[i] = y[i - 1] + sc[i] * (c[i] - y[i - 1])
    return y


def mcginley(c, n=14):
    y = np.empty_like(c)
    y[0] = c[0]
    for i in range(1, len(c)):
        y[i] = y[i - 1] + (c[i] - y[i - 1]) / (n * (c[i] / max(y[i - 1], 1e-12)) ** 4)
    return y


def gostergeler(o, h, l, c, v, dk) -> dict[str, np.ndarray]:
    g: dict[str, np.ndarray] = {}
    hl2, hlc3 = (h + l) / 2, (h + l + c) / 3
    g["macd"] = ema(c, 12) - ema(c, 26)
    g["sig"] = ema(g["macd"], 9)
    g["hist"] = g["macd"] - g["sig"]
    g["rsi"] = rsi(c)
    g["stk"], g["std"] = stoch(c, h, l)
    r = g["rsi"]
    srsi = (r - roll(r, 14, "min")) / np.maximum(roll(r, 14, "max") - roll(r, 14, "min"), 1e-12) * 100
    g["srk"] = sma(srsi, 3)
    g["srd"] = sma(g["srk"], 3)
    mid, sd = sma(c, 20), pd.Series(c).rolling(20, min_periods=1).std(ddof=0).to_numpy()
    g["bb_mid"], g["bb_lo"], g["bb_up"] = mid, mid - 2 * sd, mid + 2 * sd
    g["atr"] = atr(h, l, c)
    a10 = atr(h, l, c, 10)
    g["kc_lo"] = ema(c, 20) - 2 * a10
    g["pdi"], g["mdi"], g["adx"] = dmi(h, l, c)
    g["psar_up"] = psar(h, l)
    g["st_up"] = supertrend(h, l, c)
    g["ut_up"] = utbot(h, l, c)
    g["ao"] = sma(hl2, 5) - sma(hl2, 34)
    esa = ema(hlc3, 10)
    dd = ema(abs(hlc3 - esa), 10)
    g["wt1"] = ema((hlc3 - esa) / np.maximum(0.015 * dd, 1e-12), 21)
    g["wt2"] = sma(g["wt1"], 4)
    mf = hlc3 * v
    pos = roll(np.where(hlc3 > onc(hlc3), mf, 0), 14, "sum")
    neg = roll(np.where(hlc3 < onc(hlc3), mf, 0), 14, "sum")
    g["mfi"] = 100 - 100 / (1 + pos / np.maximum(neg, 1e-12))
    mfm = ((c - l) - (h - c)) / np.maximum(h - l, 1e-12)
    g["cmf"] = roll(mfm * v, 20, "sum") / np.maximum(roll(v, 20, "sum"), 1e-12)
    g["obv"] = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)
    g["obv_ema"] = ema(g["obv"], 20)
    g["ad"] = np.cumsum(mfm * v)
    g["ad_ema"] = ema(g["ad"], 20)
    g["willr"] = (roll(h, 14, "max") - c) / np.maximum(roll(h, 14, "max") - roll(l, 14, "min"), 1e-12) * -100
    x = 2 * ((hl2 - roll(l, 9, "min")) / np.maximum(roll(h, 9, "max") - roll(l, 9, "min"), 1e-12) - 0.5)
    val = np.empty_like(x)
    fish = np.empty_like(x)
    val[0], fish[0] = 0, 0
    for i in range(1, len(x)):
        val[i] = np.clip(0.66 * x[i] + 0.67 * val[i - 1], -0.999, 0.999)
        fish[i] = 0.5 * np.log((1 + val[i]) / (1 - val[i])) + 0.5 * fish[i - 1]
    g["fisher"], g["fisher_s"] = fish, onc(fish)
    ar_up = 100 * (14 - (pd.Series(h).rolling(15, min_periods=1).apply(lambda s: len(s) - 1 - np.argmax(s), raw=True)).to_numpy()) / 14
    ar_dn = 100 * (14 - (pd.Series(l).rolling(15, min_periods=1).apply(lambda s: len(s) - 1 - np.argmin(s), raw=True)).to_numpy()) / 14
    g["aroon_up"], g["aroon_dn"] = ar_up, ar_dn
    mom = np.diff(c, prepend=c[0])
    g["tsi"] = 100 * ema(ema(mom, 20), 5) / np.maximum(ema(ema(abs(mom), 20), 5), 1e-12)
    g["tsi_s"] = ema(g["tsi"], 5)
    g["kijun"] = (roll(h, 26, "max") + roll(l, 26, "min")) / 2
    g["tenkan"] = (roll(h, 9, "max") + roll(l, 9, "min")) / 2
    g["jaw"], g["teeth"], g["lips"] = onc(rma(hl2, 13), 8), onc(rma(hl2, 8), 5), onc(rma(hl2, 5), 3)
    g["kama"] = kama(c)
    g["mcg"] = mcginley(c)
    for n in (9, 20, 50):
        g[f"ema{n}"] = ema(c, n)
    g["sma50"] = sma(c, 50)
    g["vwma"] = roll(c * v, 20, "sum") / np.maximum(roll(v, 20, "sum"), 1e-12)
    rth = dk >= 9 * 60 + 30
    g["vwap"] = np.cumsum(np.where(rth, hlc3 * v, 0)) / np.maximum(np.cumsum(np.where(rth, v, 0)), 1e-9)
    g["vwap"][~rth] = c[~rth]
    g["vol_ort"] = sma(v, 20)
    g["netvol"] = roll(np.where(c > o, v, np.where(c < o, -v, 0)), 6, "sum")
    return g


# ───────────────────────── durum (t0) ve tetikler ─────────────────────────
def durumlar(g, o, h, l, c, v, tb: int, t0: int) -> dict[str, bool]:
    """t0 (düşüş anı) kapanışında bilinen durumlar. tb = dalganın tepe mumu."""
    ara = slice(tb + 1, t0 + 1)
    yuk6 = v[max(0, tb - 5):tb + 1].mean()
    return {
        "macd_kesti": bool((g["macd"][ara] < g["sig"][ara]).any()),
        "macd_ustte": bool(g["macd"][t0] > g["sig"][t0]),
        "macd_artıyor": bool(g["macd"][t0] > g["macd"][t0 - 1]),
        "hist_artıyor": bool(g["hist"][t0] > g["hist"][t0 - 1]),
        "macd_pozitif": bool(g["macd"][t0] > 0),
        "rsi<30": bool(g["rsi"][t0] < 30), "rsi<40": bool(g["rsi"][t0] < 40), "rsi>50": bool(g["rsi"][t0] > 50),
        "tepe_rsi>80": bool(g["rsi"][tb] > 80),
        "stoch<20": bool(g["stk"][t0] < 20), "stochrsi<20": bool(g["srk"][t0] < 20),
        "bb_alt_disi": bool(c[t0] < g["bb_lo"][t0]), "bb_orta_ustu": bool(c[t0] > g["bb_mid"][t0]),
        "keltner_alti": bool(c[t0] < g["kc_lo"][t0]),
        "vwap_ustu": bool(c[t0] > g["vwap"][t0]), "ema20_ustu": bool(c[t0] > g["ema20"][t0]),
        "ema9>ema20": bool(g["ema9"][t0] > g["ema20"][t0]), "ema50_ustu": bool(c[t0] > g["ema50"][t0]),
        "sma50_ustu": bool(c[t0] > g["sma50"][t0]),
        "adx>25_+di": bool(g["adx"][t0] > 25 and g["pdi"][t0] > g["mdi"][t0]),
        "psar_yukari": bool(g["psar_up"][t0]), "supertrend_yukari": bool(g["st_up"][t0]),
        "utbot_yukari": bool(g["ut_up"][t0]),
        "ao>0": bool(g["ao"][t0] > 0), "ao_artıyor": bool(g["ao"][t0] > g["ao"][t0 - 1]),
        "wt<-53": bool(g["wt1"][t0] < -53), "wt1>wt2": bool(g["wt1"][t0] > g["wt2"][t0]),
        "mfi<20": bool(g["mfi"][t0] < 20), "mfi>50": bool(g["mfi"][t0] > 50), "cmf>0": bool(g["cmf"][t0] > 0),
        "obv>ema": bool(g["obv"][t0] > g["obv_ema"][t0]), "ad>ema": bool(g["ad"][t0] > g["ad_ema"][t0]),
        "willr<-80": bool(g["willr"][t0] < -80), "fisher<-1.5": bool(g["fisher"][t0] < -1.5),
        "aroon_up>dn": bool(g["aroon_up"][t0] > g["aroon_dn"][t0]), "tsi>sinyal": bool(g["tsi"][t0] > g["tsi_s"][t0]),
        "kijun_ustu": bool(c[t0] > g["kijun"][t0]), "tenkan>kijun": bool(g["tenkan"][t0] > g["kijun"][t0]),
        "alligator_yukari": bool(g["lips"][t0] > g["teeth"][t0] > g["jaw"][t0]),
        "kama_ustu": bool(c[t0] > g["kama"][t0]), "mcginley_ustu": bool(c[t0] > g["mcg"][t0]),
        "vwma_ustu": bool(c[t0] > g["vwma"][t0]),
        "atr50_uzak>5": bool((c[t0] - g["sma50"][t0]) / max(g["atr"][t0], 1e-12) > 5),
        "dusus_hacmi_dusuk": bool(v[ara].mean() < 0.7 * yuk6),
        "dusus_hacmi_yuksek": bool(v[ara].mean() > 1.3 * yuk6),
        "netvol>0": bool(g["netvol"][t0] > 0),
        "hizli_dusus": bool(t0 - tb <= 2), "yavas_dusus": bool(t0 - tb >= 5),
        "t0_yesil": bool(c[t0] > o[t0]),
    }


def tetik_dizileri(g, o, h, l, c, tb: int) -> dict[str, np.ndarray]:
    """Her mum için tetik (bool). 'kesmeden_don' tepeden beri MACD hiç sinyalin altına inmediyse."""
    def yukari_kes(a, b):
        return (a > b) & (onc(a) <= onc(b))
    n = len(c)
    kesti_once = np.zeros(n, bool)
    alt = g["macd"] < g["sig"]
    kesti_once[tb + 1:] = np.maximum.accumulate(alt[tb + 1:])
    return {
        "macd_yukari_kes": yukari_kes(g["macd"], g["sig"]),
        "macd_kesmeden_don": (~kesti_once) & (g["macd"] > onc(g["macd"])) & (onc(g["macd"]) <= onc(g["macd"], 2)),
        "hist_don": (g["hist"] > onc(g["hist"])) & (onc(g["hist"]) <= onc(g["hist"], 2)) & (g["hist"] < 0),
        "rsi_30_ustu": yukari_kes(g["rsi"], np.full(n, 30.0)), "rsi_40_ustu": yukari_kes(g["rsi"], np.full(n, 40.0)),
        "stoch_kes": yukari_kes(g["stk"], g["std"]) & (onc(g["stk"]) < 30),
        "stochrsi_kes": yukari_kes(g["srk"], g["srd"]) & (onc(g["srk"]) < 30),
        "ema9_ustu": yukari_kes(c, g["ema9"]), "vwap_geri": yukari_kes(c, g["vwap"]),
        "psar_don": g["psar_up"] & ~onc(g["psar_up"]), "supertrend_don": g["st_up"] & ~onc(g["st_up"]),
        "utbot_al": g["ut_up"] & ~onc(g["ut_up"]),
        "ao_yesil": (g["ao"] > onc(g["ao"])) & (onc(g["ao"]) <= onc(g["ao"], 2)),
        "wt_kes": yukari_kes(g["wt1"], g["wt2"]), "fisher_kes": yukari_kes(g["fisher"], g["fisher_s"]),
        "willr_-80_ustu": yukari_kes(g["willr"], np.full(n, -80.0)),
        "bb_alt_geri": yukari_kes(c, g["bb_lo"]), "tsi_kes": yukari_kes(g["tsi"], g["tsi_s"]),
        "tenkan_ustu": yukari_kes(c, g["tenkan"]),
        "onceki_tepe_kir": c > onc(h),
        "yesil_mum": c > o,
    }


def cikis(o, h, l, c, j: int, e: float, stop: float, hedef: float, son: int) -> float:
    for t in range(j, son + 1):
        if l[t] <= stop:
            return (min(stop, o[t]) / e - 1) * 100 if t > j else (stop / e - 1) * 100
        if h[t] >= hedef and t > j:
            return (max(hedef, o[t]) / e - 1) * 100
    return (c[son] / e - 1) * 100


def islemler(o, h, l, c, j: int, P: float, dip: float, son: int) -> dict[str, float]:
    e = o[j]
    out = {}
    for ad, st, hd in (("s8/tepe", e * 0.92, P), ("s8/+10", e * 0.92, e * 1.10), ("dip/tepe", min(dip * 0.99, e * 0.99), P)):
        out[ad] = cikis(o, h, l, c, j, e, st, hd, son) - MALIYET if hd > e else np.nan
    for x in SEKME:                      # yarım V: hedef = alışta bilinen dip × (1 + x) (kullanıcı 12 Ara)
        hd = dip * (1 + x / 100)
        out[f"s8/dip+{x}"] = cikis(o, h, l, c, j, e, e * 0.92, hd, son) - MALIYET if hd > e * 1.005 else np.nan
        out[f"dipS/dip+{x}"] = (cikis(o, h, l, c, j, e, min(dip * 0.99, e * 0.99), hd, son) - MALIYET
                                if hd > e * 1.005 else np.nan)
    return out


# ───────────────────────── hisse-gün işleme ─────────────────────────
def bes_dk(g: pd.DataFrame) -> pd.DataFrame:
    b = (g.dk // 5) * 5
    return g.assign(b=b).groupby("b").agg(o=("open", "first"), h=("high", "max"), l=("low", "min"),
                                          c=("close", "last"), v=("volume", "sum")).reset_index()


def hisse_gun(x: pd.DataFrame, pc: float, gun: str, sym: str) -> tuple[list[dict], list[dict]]:
    dk = x.b.to_numpy()
    o, h, l, c, v = (x[k].to_numpy(float) for k in "ohlcv")
    if len(c) < 40:
        return [], []
    g = gostergeler(o, h, l, c, v, dk)
    son = int(np.searchsorted(dk, KAPANIS, side="right")) - 1
    seans = np.flatnonzero((dk >= 9 * 60 + 30) & (dk <= KAPANIS))
    if not len(seans):
        return [], []
    a = int(seans[0])
    durum_satir, tetik_satir = [], []
    tb, t0 = a, None
    for i in range(a + 1, son + 1):
        if t0 is None:
            if c[i] >= c[tb]:
                tb = i
                continue
            if c[i] <= c[tb] * (1 - D / 100) and BAS <= dk[i] <= SON_OLAY and (c[tb] / pc - 1) * 100 >= G_MIN \
                    and i + 1 <= son:
                t0 = i
                P = c[tb]
                ileri = np.flatnonzero(c[t0 + 1:son + 1] >= P)
                bitis = t0 + 1 + int(ileri[0]) if len(ileri) else son
                dipc = t0 + int(np.argmin(c[t0:bitis + 1]))
                sekme = float(c[dipc + 1:son + 1].max() / c[dipc] - 1) * 100 if dipc < son else 0.0
                dolar = float((c[max(0, t0 - 5):t0 + 1] * v[max(0, t0 - 5):t0 + 1]).sum())
                ortak = {"gun": gun, "sym": sym, "saat": dk[t0] / 60, "gun_deg": (P / pc - 1) * 100,
                         "fiyat": float(c[t0]), "dolar30": dolar, "tam_v": bool(len(ileri)), "sekme": sekme}
                durum = durumlar(g, o, h, l, c, v, tb, t0)
                durum_satir.append(ortak | durum | islemler(o, h, l, c, t0 + 1, P, float(l[tb:t0 + 1].min()), son))
                tet = tetik_dizileri(g, o, h, l, c, tb)
                ust = min(bitis, t0 + TETIK_PENCERE, int(np.searchsorted(dk, SON_OLAY, side="right")) - 1, son - 1)
                for ad, m in tet.items():
                    k = np.flatnonzero(m[t0 + 1:ust + 1])
                    if not len(k):
                        continue
                    j = t0 + 1 + int(k[0])
                    if c[j] >= P:
                        continue
                    dip = float(l[t0:j + 1].min())
                    tetik_satir.append(ortak | {"tetik": ad, "tetik_dk": int(j - t0), "dip_uzak": (c[j] / dip - 1) * 100}
                                       | islemler(o, h, l, c, j + 1, P, dip, son)
                                       | {"d_" + k_: v_ for k_, v_ in durum.items()})
            continue
        # dalga açık: tepe geri alınırsa kapanır
        if c[i] >= P:
            tb, t0 = i, None
    return durum_satir, tetik_satir


def gun_isle(args) -> tuple[list[dict], list[dict]]:
    p, onceki = args
    gun = p.stem
    d = pd.read_pickle(p)
    d["dk"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).to_numpy()
    a_out, b_out = [], []
    for sym, gr in d.groupby("symbol", sort=False):
        pc = onceki.get((sym, gun))
        if not pc or np.isnan(pc) or gr.high.max() / pc - 1 < G_MIN / 100:
            continue
        gr = gr[gr.dk < 16 * 60]
        a, b = hisse_gun(bes_dk(gr), float(pc), gun, sym)
        a_out += a
        b_out += b
    return a_out, b_out


# ───────────────────────── rapor ─────────────────────────
CIK = ["s8/tepe", "s8/+10", "dip/tepe"]
CIK_SEKME = [f"{a}/dip+{x}" for x in (10, 20, 25, 35) for a in ("s8", "dipS")]


def ozet(x: pd.DataFrame, kol: str) -> dict:
    s = x.gun >= SINAV
    ay = x.groupby(x.gun.str[:7])[kol].mean()
    return {"n": len(x), "ort": x[kol].mean(), "karli": (x[kol] > 0).mean() * 100, "egitim": x.loc[~s, kol].mean(),
            "sinav": x.loc[s, kol].mean(), "aylar": f"{(ay > 0).sum()}/{len(ay)}"}


def rapor(A: pd.DataFrame, B: pd.DataFrame) -> str:
    out = [f"V + indikatör testi — {A.gun.min()} … {A.gun.max()} · 5 dk mum · {len(A)} düşüş dalgası "
           f"(gün ≥ %{G_MIN:.0f}, tepeden −%{D:.0f}) · NET % (maliyet {MALIYET})",
           f"Taban: tam V oranı %{A.tam_v.mean() * 100:.1f} · t0'dan sonra al: "
           + " · ".join(f"{k} {A[k].mean():+.2f}" for k in CIK), ""]
    durum_kol = [k for k in A.columns if k not in ("gun", "sym", "saat", "gun_deg", "fiyat", "dolar30", "tam_v", "sekme",
                                                *CIK, *CIK_SEKME)]
    out.append("== A) DURUM — t0'da doğru olunca V oranı ve t0 sonrası alış (s8/tepe) · yanlış olunca kıyas ==")
    rows = []
    for k in durum_kol:
        m = A[k]
        if m.sum() < 50 or (~m).sum() < 50:
            continue
        rows.append({"durum": k, "n_dogru": int(m.sum()), "V%_dogru": A.tam_v[m].mean() * 100,
                     "V%_yanlis": A.tam_v[~m].mean() * 100, "R_dogru": A["s8/tepe"][m].mean(),
                     "R_yanlis": A["s8/tepe"][~m].mean(), "R_eg": A["s8/tepe"][m & (A.gun < SINAV)].mean(),
                     "R_sn": A["s8/tepe"][m & (A.gun >= SINAV)].mean()})
    out.append(pd.DataFrame(rows).sort_values("V%_dogru", ascending=False).round(2).to_string(index=False))

    out += ["", "== MACD sorusu: tepeden düşüşte mavi sarının altına İNDİ mi? (A) =="]
    for ad, m in (("indi (macd_kesti)", A.macd_kesti), ("inmedi", ~A.macd_kesti)):
        out.append(f"  {ad:18s} n={m.sum():5d} · tam V %{A.tam_v[m].mean() * 100:.1f} · "
                   + " · ".join(f"{k} {A[k][m].mean():+.2f}" for k in CIK))

    out += ["", "== B) TETİK — t0'dan sonra ilk tetikte al (tüm dalgalar) =="]
    rows = [{"tetik": t, "cikis": k, **ozet(x, k)} for t, x in B.groupby("tetik") for k in CIK]
    tb_ = pd.DataFrame(rows).sort_values("ort", ascending=False)
    out.append(tb_.round(2).to_string(index=False))

    out += ["", "== B × A — tetik + durum kombinasyonları (n ≥ 150, eğitim VE sınav > 0), en iyi 40 =="]
    dk_ = [c for c in B.columns if c.startswith("d_")]
    rows = []
    for t, x in B.groupby("tetik"):
        for d_ in dk_:
            for val in (True, False):
                y = x[x[d_] == val]
                if len(y) < 150:
                    continue
                for k in CIK:
                    r = ozet(y, k)
                    if r["egitim"] > 0 and r["sinav"] > 0:
                        rows.append({"tetik": t, "durum": ("" if val else "DEĞİL ") + d_[2:], "cikis": k, **r})
    kom = pd.DataFrame(rows)
    toplam_b = len(B.tetik.unique()) * len(dk_) * 2 * len(CIK)
    out.append(f"  denenen ~{toplam_b} kombinasyon, geçen {len(kom)}")
    if len(kom):
        out.append(kom.sort_values("ort", ascending=False).head(40).round(2).to_string(index=False))

    out += ["", "== A × A — iki durum birlikte, t0 sonrası al (n ≥ 150, eğitim VE sınav > 0), en iyi 30 =="]
    rows = []
    bool_k = [k for k in durum_kol if A[k].dtype == bool]
    for k1, k2 in combinations(bool_k, 2):
        for v1 in (True, False):
            for v2 in (True, False):
                y = A[(A[k1] == v1) & (A[k2] == v2)]
                if len(y) < 150:
                    continue
                for k in CIK:
                    r = ozet(y, k)
                    if r["egitim"] > 0 and r["sinav"] > 0:
                        rows.append({"d1": ("" if v1 else "¬") + k1, "d2": ("" if v2 else "¬") + k2, "cikis": k,
                                     "V%": y.tam_v.mean() * 100, **r})
    aa = pd.DataFrame(rows)
    out.append(f"  denenen ~{len(bool_k) * (len(bool_k) - 1) // 2 * 4 * len(CIK)} kombinasyon, geçen {len(aa)}")
    if len(aa):
        out.append(aa.sort_values("ort", ascending=False).head(30).round(2).to_string(index=False))
    return "\n".join(out)


def sekme_raporu(A: pd.DataFrame, B: pd.DataFrame) -> str:
    out = ["", "== YARIM V — dalga dibinden (kapanış) sonra 15:59'a kadar en yüksek kapanış ne kadar sekti? =="]
    for x in (10, 20, 25, 35):
        out.append(f"  dipten ≥ +%{x}: %{(A.sekme >= x).mean() * 100:.1f} dalga")
    out.append(f"  (tam V = eski tepe: %{A.tam_v.mean() * 100:.1f}) · sekme medyanı +%{A.sekme.median():.1f}")
    out += ["", "== YARIM V hedefleri — t0 sonrası al (A) · hedef = alışta bilinen dip × (1+x) =="]
    out.append(pd.DataFrame([{"cikis": k, **ozet(A.dropna(subset=[k]), k)} for k in CIK_SEKME]).round(2).to_string(index=False))
    out += ["", "== YARIM V hedefleri — her tetik (B), en iyi 30 =="]
    rows = [{"tetik": t, "cikis": k, **ozet(x.dropna(subset=[k]), k)} for t, x in B.groupby("tetik") for k in CIK_SEKME]
    out.append(pd.DataFrame(rows).sort_values("ort", ascending=False).head(30).round(2).to_string(index=False))
    out += ["", "== YARIM V × durum (n ≥ 150, eğitim VE sınav > 0), en iyi 25 =="]
    rows = []
    for t, x in B.groupby("tetik"):
        for d_ in [c for c in B.columns if c.startswith("d_")]:
            y = x[x[d_]]
            for k in CIK_SEKME:
                z = y.dropna(subset=[k])
                if len(z) < 150:
                    continue
                r = ozet(z, k)
                if r["egitim"] > 0 and r["sinav"] > 0:
                    rows.append({"tetik": t, "durum": d_[2:], "cikis": k, **r})
    kom = pd.DataFrame(rows)
    out.append(f"  geçen {len(kom)}")
    if len(kom):
        out.append(kom.sort_values("ort", ascending=False).head(25).round(2).to_string(index=False))
    return "\n".join(out)


def likit_kontrol(A: pd.DataFrame, B: pd.DataFrame) -> str:
    out = ["", "== Likidite kontrolü (son 30 dk ≥ 1M$) — tüm tetikler, s8/tepe ve dip/tepe =="]
    Bl = B[B.dolar30 >= 1e6]
    rows = [{"tetik": t, "cikis": k, **ozet(x, k)} for t, x in Bl.groupby("tetik") for k in ("s8/tepe", "dip/tepe")]
    out.append(pd.DataFrame(rows).sort_values("ort", ascending=False).round(2).to_string(index=False))
    Al = A[A.dolar30 >= 1e6]
    out.append(f"  likit t0 sonrası al: n={len(Al)} · " + " · ".join(f"{k} {Al[k].mean():+.2f}" for k in CIK)
               + f" · tam V %{Al.tam_v.mean() * 100:.1f}")
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "rapor" in sys.argv and ONB.exists():
        A, B = pd.read_pickle(ONB)
    else:
        gunluk = pd.read_pickle(VERI / "gunluk.pkl")
        onceki = {(s, str(d)): pc for s, d, pc in zip(gunluk.symbol, gunluk.day, gunluk.prev_close)}
        dosyalar = sorted((VERI / "dk").glob("*.pkl"))
        a_all, b_all = [], []
        with ProcessPoolExecutor() as ex:
            for n, (a, b) in enumerate(ex.map(gun_isle, [(p, onceki) for p in dosyalar], chunksize=2), 1):
                a_all += a
                b_all += b
                if n % 25 == 0:
                    print(f"{n}/{len(dosyalar)} gün · {len(a_all)} dalga", flush=True)
        A, B = pd.DataFrame(a_all), pd.DataFrame(b_all)
        pd.to_pickle((A, B), ONB)
    txt = rapor(A, B) + "\n" + likit_kontrol(A, B) + "\n" + sekme_raporu(A, B)
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
