"""TradingView'deki Pine scriptlerinin 1 yıllık yan yana sınavı (30 Kas 2026).

Kaynaklar pine-facade'dan okundu (editöre dokunmadan). 8 kayıtlı script → 6 farklı kural:
  swing_gunluk : "Buğra Çoklu Hisse Swing"  (1D · BB üst kesişi / ADX>25 yeni · SAT VWMA20+EMA50 altı · 1,5 ATR stop · 20 gün)
  v1_gunluk    : "Buğra Çoklu Hisse v1"     (aynı, süre sınırı yok)
  swing5       : "Buğra Çoklu Hisse Swing 5dk" (5 dk · aynı AL/SAT · 20 mum · 15:55 kapat · premarket girişi)
  gap_v1       : "Buğra Gap Avcısı 5dk"     (GAP AL: gap≥10, PM hacmi, dünkü hacim · HA yeşile dönüş+MACD+VWAP · −6 stop, −8 iz)
  gap_v2       : "Gap Avcısı 5dk v2 / v3"   (GAP AL + HACİM AL; v3 = v2 Heikin-Ashi grafiğe karşı korumalı, kural aynı)
  momentum     : "Buğra Momentum Avcısı 1dk" (Warrior: ateşleme / PM tepe kırılımı / bayrak + 16 gösterge skoru ≥ 9, 2R yarı)
  yuksek       : "yüksek" (Pine olduğu gibi: günün ilk sinyali, −%5 geri çekilme, +5/−8/15:59) ve GİR alt kümesi

Yanlılık: dakika verisi (data_tam/dk) sadece gün içinde +%5'e değen hisseleri içerir. Bu yüzden gün içi işlemler
yalnızca GİRİŞ ANINDA gün ≥ %5 ise (o an bilinen bilgi) sayılır → `kapsam` sütunu. GAP AL (açılış ≥ +%10) ve
Momentum (gün ≥ %10 şartı) zaten tamamen kapsamda. Günlük swing tüm piyasa günlük veriyle (≥1 $, ≥1 M$ hacim).

Maliyet: normal seans gidiş-dönüş %0,7, uzatılmış seans girişi %1,5; günlük swing %0,2 (likit hisseler).
    py -m backtest.pine_karsilastir          → sonuc/pine_karsilastir.pkl + .txt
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
from backtest import yuksek_coklu as YC  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
CIKTI = KOK / "sonuc" / "pine_karsilastir.pkl"
RAPOR = KOK / "sonuc" / "pine_karsilastir.txt"
SINAV = date(2026, 6, 11)
MAL_RTH, MAL_UZ, MAL_GUNLUK = 0.7, 1.5, 0.2
KAPSAM_GUN = 5.0


# ───────────────────────── yardımcı göstergeler (Pine karşılıkları) ─────────────────────────
def _r(x, n, f):
    return getattr(pd.Series(x).rolling(n, min_periods=n), f)().to_numpy()


def ema_na(x: np.ndarray, n: int) -> np.ndarray:
    """ta.ema: ilk n geçerli değerin SMA'sı ile başlar, baştaki na'ları atlar."""
    out = np.full(len(x), np.nan)
    ok = np.nonzero(~np.isnan(x))[0]
    if len(ok) < n:
        return out
    b = ok[0]
    out[b:] = S.ema(np.nan_to_num(x[b:]), n)
    return out


def rsi(c, n=14):
    ch = np.diff(c, prepend=np.nan)
    up, dn = S._rma(np.where(np.isnan(ch), np.nan, np.maximum(ch, 0)), n), S._rma(np.where(np.isnan(ch), np.nan, -np.minimum(ch, 0)), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = 100 - 100 / (1 + up / dn)
    return np.where(dn == 0, 100.0, np.where(up == 0, 0.0, r))


def sar(h, l, c, start=0.02, inc=0.02, mx=0.2):
    n = len(c)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    res = mm = acc = 0.0
    below = False
    for i in range(1, n):
        first = False
        if i == 1:
            below = c[1] > c[0]
            mm, res = (h[1], l[0]) if below else (l[1], h[0])
            first, acc = True, start
        res = res + acc * (mm - res)
        if below and res > l[i]:
            first, below, res, mm, acc = True, False, max(h[i], mm), l[i], start
        elif not below and res < h[i]:
            first, below, res, mm, acc = True, True, min(l[i], mm), h[i], start
        if not first:
            if below and h[i] > mm:
                mm, acc = h[i], min(acc + inc, mx)
            elif not below and l[i] < mm:
                mm, acc = l[i], min(acc + inc, mx)
        if below:
            res = min(res, l[i - 1], l[i - 2]) if i > 1 else min(res, l[i - 1])
        else:
            res = max(res, h[i - 1], h[i - 2]) if i > 1 else max(res, h[i - 1])
        out[i] = res
    return out


def supertrend_yon(h, l, c, atr, factor=3.0):
    n = len(c)
    src = (h + l) / 2
    ub0, lb0 = src + factor * atr, src - factor * atr
    ub, lb, st = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    yon = np.ones(n)
    for i in range(n):
        plb = 0.0 if i == 0 or np.isnan(lb[i - 1]) else lb[i - 1]
        pub = 0.0 if i == 0 or np.isnan(ub[i - 1]) else ub[i - 1]
        pc = c[i - 1] if i else np.nan
        lb[i] = lb0[i] if (lb0[i] > plb or pc < plb) else plb
        ub[i] = ub0[i] if (ub0[i] < pub or pc > pub) else pub
        if i == 0 or np.isnan(atr[i - 1]):
            yon[i] = 1
        elif st[i - 1] == pub:
            yon[i] = -1 if c[i] > ub[i] else 1
        else:
            yon[i] = 1 if c[i] < lb[i] else -1
        st[i] = lb[i] if yon[i] == -1 else ub[i]
    return yon


def ha(o, h, l, c):
    hc = (o + h + l + c) / 4
    ho = np.empty(len(c))
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(c)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return ho, hc


def macd(c):
    m = ema_na(c, 12) - ema_na(c, 26)
    return m, ema_na(m, 9)


# ───────────────────────── 5 dk mum ─────────────────────────
def bes_dk(x: pd.DataFrame) -> pd.DataFrame:
    t = x.set_index("timestamp")
    r = t.resample("5min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["close"])
    return r.reset_index()


def _saat(ts: pd.Series) -> np.ndarray:
    return (ts.dt.hour + ts.dt.minute / 60).to_numpy()


def _maliyet(saat: float) -> float:
    return MAL_RTH if 9.5 <= saat < 16.0 else MAL_UZ


# ───────────────────────── Swing 5dk ─────────────────────────
def swing5(b: pd.DataFrame, pc: float) -> list[dict]:
    o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    s = _saat(b["timestamp"])
    if len(c) < 30:
        return []
    g = S.gostergeler(o, h, l, c, v)
    al = np.zeros(len(c), bool)
    for i, _ in S.al_sinyalleri(c, g):
        al[i] = True
    pencere = (s >= 4.0) & (s < 16.0)
    rth = np.nonzero((s >= 9.5) & (s < 16.0))[0]
    son_rth = rth[-1] if len(rth) else -1
    out, poz = [], None
    for i in range(len(c)):
        if poz is not None:
            e, stop, ib = poz
            neden = None
            if c[i] < g.vw[i] and c[i] < g.e50[i]:
                neden = "SAT"
            elif not np.isnan(stop) and c[i] < stop:
                neden = "STOP"
            elif i - ib >= 20:
                neden = "SÜRE"
            elif i == son_rth:
                neden = "GÜN SONU"
            if neden:
                out.append(_kayit(s[ib], c[ib], c[i], pc, neden))
                poz = None
            continue
        if al[i] and pencere[i] and i != son_rth and s[i] < 16.0:
            poz = (c[i], c[i] - 1.5 * g.atr[i], i)
    if poz is not None:  # RTH bitti ama mum yok
        e, stop, ib = poz
        j = son_rth if son_rth >= ib else len(c) - 1
        out.append(_kayit(s[ib], c[ib], c[j], pc, "GÜN SONU"))
    return out


def _kayit(saat, giris, cikis, pc, neden, r=None) -> dict:
    gun = (giris / pc - 1) * 100
    r = (cikis / giris - 1) * 100 if r is None else r
    return {"saat": float(saat), "giris": float(giris), "gun": gun, "r": float(r), "neden": neden,
            "mal": _maliyet(saat), "kapsam": gun >= KAPSAM_GUN}


# ───────────────────────── Gap Avcısı ─────────────────────────
def gap_avcisi(b: pd.DataFrame, pc: float, ort_hacim: float, dun_hacim: float, surum: int) -> list[dict]:
    if not (ort_hacim and ort_hacim > 0 and pc > 0):
        return []
    o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    s = _saat(b["timestamp"])
    rth = (s >= 9.5) & (s < 16.0)
    if not rth.any():
        return []
    i0 = int(np.argmax(rth))
    acilis = o[i0]
    pm_hacim = v[s < 9.5].sum()
    gap = (acilis / pc - 1) * 100
    pvr = dun_hacim / ort_hacim if dun_hacim == dun_hacim else np.nan
    fiyat_ok = 1.0 <= acilis <= 100.0
    gap_gun = gap >= 10 and pm_hacim / ort_hacim * 100 >= 10 and pvr >= 1 and fiyat_ok
    hacim_gun = surum >= 2 and abs(gap) <= 5 and pvr >= 1 and fiyat_ok
    if not (gap_gun or hacim_gun):
        return []
    ho, hc = ha(o, h, l, c)
    yesil = hc > ho
    donus = yesil & ~np.roll(yesil, 1)
    donus[0] = False
    m, ms = macd(c)
    tip = (h + l + c) / 3
    pv = np.cumsum(np.where(rth, tip * v, 0.0))
    vv = np.cumsum(np.where(rth, v, 0.0))
    n_rth = np.cumsum(rth)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = pv / vv
        ort_mum = (vv - v) / (n_rth - 1)
    gap_son = 11.5 if surum == 1 else 11.5 + 5 / 60
    for i in range(i0, len(c)):
        if not rth[i] or s[i] >= 15 + 55 / 60:
            continue
        al = None
        if gap_gun and 9.5 + 5 / 60 <= s[i] < gap_son and donus[i] and m[i] > ms[i] and c[i] > vwap[i]:
            al = "GAP AL"
        elif (hacim_gun and 9.75 <= s[i] < 15 + 5 / 60 and n_rth[i] > 1 and v[i] >= 8 * ort_mum[i]
              and c[i] > o[i] and c[i] > vwap[i] and 6 <= (c[i] / acilis - 1) * 100 <= 50):
            al = "HACİM AL"
        if al is None:
            continue
        giris, tepe, stop = c[i], c[i], c[i] * 0.94
        for j in range(i + 1, len(c)):
            if l[j] <= stop:
                return [_kayit(s[i], giris, min(stop, o[j]), pc, al) | {"modul": al, "cikis": "STOP"}]
            tepe = max(tepe, h[j])
            if 15 + 55 / 60 <= s[j] or s[j] >= 16.0:
                return [_kayit(s[i], giris, c[j], pc, al) | {"modul": al, "cikis": "GÜN SONU"}]
            if c[j] < tepe * 0.92:
                return [_kayit(s[i], giris, c[j], pc, al) | {"modul": al, "cikis": "SAT"}]
        return [_kayit(s[i], giris, c[-1], pc, al) | {"modul": al, "cikis": "VERİ SONU"}]
    return []


# ───────────────────────── Momentum Avcısı 1dk ─────────────────────────
def momentum(x: pd.DataFrame, pc: float) -> list[dict]:
    o, h, l, c, v = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    s = _saat(x["timestamp"])
    n = len(c)
    gunp = (c / pc - 1) * 100
    if n < 60 or not (gunp >= 10).any():
        return []
    hl2, hlc3 = (h + l) / 2, (h + l + c) / 3
    e9, e20 = ema_na(c, 9), ema_na(c, 20)
    vwap = np.cumsum(hlc3 * v) / np.maximum(np.cumsum(v), 1e-9)
    dip, dim, adx, atr = S.dmi(h, l, c, 14)
    vol_ort = S.sma(v, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        rvol = np.where(vol_ort > 0, v / vol_ort, 0.0)
    m, ms = macd(c)
    r = rsi(c)
    lo14, hi14 = _r(r, 14, "min"), _r(r, 14, "max")
    with np.errstate(invalid="ignore", divide="ignore"):
        stoch = 100 * (r - lo14) / (hi14 - lo14)
    sk = _r(stoch, 3, "mean")
    sd = _r(sk, 3, "mean")
    esa = ema_na(hlc3, 10)
    dd = ema_na(np.abs(hlc3 - esa), 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = np.where(dd == 0, 0.0, (hlc3 - esa) / (0.015 * dd))
    wt1 = ema_na(ci, 21)
    wt2 = _r(wt1, 4, "mean")
    ps = sar(h, l, c)
    hh14, ll14 = _r(h, 14, "max"), _r(l, 14, "min")
    with np.errstate(invalid="ignore", divide="ignore"):
        wr = 100 * (c - hh14) / (hh14 - ll14)
    pch = np.diff(c, prepend=np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        tsi = ema_na(ema_na(pch, 20), 5) / ema_na(ema_na(np.abs(pch), 20), 5)
    smi_s = ema_na(tsi, 5)
    smi_o = tsi - smi_s
    ho, hc = ha(o, h, l, c)
    haho = ema_na(hc - ho, 3)
    ch3 = np.diff(hlc3, prepend=np.nan)
    up = _r(v * np.where(ch3 <= 0, 0, hlc3), 14, "sum")
    dn = _r(v * np.where(ch3 >= 0, 0, hlc3), 14, "sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        mfi = 100 - 100 / (1 + up / dn)
        mfm = np.where(h != l, ((c - l) - (h - c)) / (h - l), 0.0)
        cmf_den = _r(v, 20, "sum")
        cmf = np.where(cmf_den > 0, _r(mfm * v, 20, "sum") / cmf_den, 0.0)
    hp, lp = np.roll(h, 1), np.roll(l, 1)
    demax = np.where(h > hp, h - hp, 0.0)
    demin = np.where(l < lp, lp - l, 0.0)
    demax[0] = demin[0] = 0.0
    dmx = _r(demax, 14, "mean")
    dden = dmx + _r(demin, 14, "mean")
    with np.errstate(invalid="ignore", divide="ignore"):
        dem = np.where(dden > 0, dmx / dden, 0.5)
    yon = supertrend_yon(h, l, c, _rma_atr(h, l, c, 10))

    def donch(k):
        return (_r(l, k, "min") + _r(h, k, "max")) / 2
    span_a = (donch(9) + donch(26)) / 2
    span_b = donch(52)
    sa25, sb25 = np.nan_to_num(_kay(span_a, 25)), np.nan_to_num(_kay(span_b, 25))
    bulut = np.maximum(sa25, sb25)
    bbm = S.sma(c, 20)
    ao = S.sma(hl2, 5) - S.sma(hl2, 34)
    gt = lambda a, b_: np.nan_to_num(a, nan=-np.inf) > np.nan_to_num(b_, nan=np.inf)  # noqa: E731 — na → yanlış
    skor = (gt(m, ms).astype(int) + gt(r, 50) + gt(sk, sd) + gt(wt1, wt2) + gt(c, ps) + gt(wr, -50) + gt(tsi, smi_s)
            + gt(smi_o, _kay(smi_o, 1)) + gt(haho, 0) + (gt(adx, 20) & gt(dip, dim)) + gt(mfi, 50) + gt(cmf, 0)
            + gt(dem, 0.5) + (yon < 0) + gt(c, bulut) + (gt(c, bbm) & gt(ao, _kay(ao, 1))))

    yesil = c > o
    fiyat_ok = (c >= 1) & (c <= 20)
    atr1 = np.where(np.isnan(_kay(atr, 1)), atr, _kay(atr, 1))
    hh30 = _kay(_r(h, 30, "max"), 1)
    ign = fiyat_ok & yesil & gt(c, hh30) & (rvol >= 5) & gt(c - o, 0.8 * atr1) & gt(c, vwap) & (skor >= 9)
    pm = np.where(s < 9.5, h, np.nan)
    pm_tepe = np.fmax.accumulate(np.where(np.isnan(pm), -np.inf, pm))
    pm_tepe = np.where(np.isinf(pm_tepe), np.nan, pm_tepe)
    piyasa = (s >= 9.5) & (s < 16.0)
    pmsig = (fiyat_ok & piyasa & gt(c, pm_tepe) & ~gt(_kay(c, 1), pm_tepe) & yesil & (rvol >= 3) & (skor >= 9))
    is_pb = (c < o) | (h < _kay(h, 1))
    pbrun = np.zeros(n, int)
    for i in range(n):
        pbrun[i] = pbrun[i - 1] + 1 if (i and is_pb[i]) else (1 if is_pb[i] else 0)
    prev_pb = _kay(pbrun.astype(float), 1)
    pb_low = np.array([l[max(0, i - int(max(np.nan_to_num(prev_pb[i]), 1))):i + 1].min() for i in range(n)])
    pole_hi = _kay(_r(h, 15, "max"), 1)
    pole_lo = _kay(_r(l, 30, "min"), 1)
    rng = pole_hi - pole_lo
    with np.errstate(invalid="ignore", divide="ignore"):
        pole_ok = gt(pole_lo, 0) & gt(rng / pole_lo * 100, 5.0 - 1e-12)
        retr = np.where(rng > 0, (pole_hi - pb_low) / rng * 100, 100.0)
    flag = (fiyat_ok & (prev_pb >= 1) & (prev_pb <= 5) & yesil & gt(c, _kay(h, 1)) & pole_ok & (retr <= 50)
            & gt(pb_low, vwap) & gt(c, e9) & gt(e9, e20) & (rvol >= 1.5) & (skor >= 9) & ~gt(c - e9, 4 * atr))
    ha_kir = hc < ho
    zayif = gt(e9, c).astype(int) + gt(ms, m) + ha_kir + gt(ps, c)
    cik_denge = gt(vwap, c) | (zayif >= 3)
    oyunda = gunp >= 10
    hacim_ok = v >= 1000

    out, ipos = [], None
    tr_gun, son_stop = 0, -100000
    for i in range(n):
        satti = False
        if ipos is not None:
            e, ist, st, tgt, hit, ib, etiket = ipos
            cik, px = False, c[i]
            if l[i] <= st:
                cik, px = True, (o[i] if o[i] < st else st)
                if not hit:
                    son_stop = i
            else:
                if hit and i:
                    st = max(st, l[i - 1])
                if not hit and h[i] >= tgt:
                    hit, st = True, max(st, e)
                if cik_denge[i]:
                    cik, px = True, c[i]
            if cik:
                rr = (px / e - 1) * 100
                r_top = 0.5 * (tgt / e - 1) * 100 + 0.5 * rr if hit else rr
                out.append(_kayit(s[ib], e, px, pc, etiket, r=r_top) | {"modul": etiket})
                ipos, satti = None, True
            else:
                ipos = (e, ist, st, tgt, hit, ib, etiket)
        if ipos is None and not satti and oyunda[i] and hacim_ok[i] and tr_gun < 6 and i - son_stop > 5 \
                and (ign[i] or pmsig[i] or flag[i]):
            etiket = "ateşleme" if ign[i] else "PM kırılım" if pmsig[i] else "bayrak"
            ham = pb_low[i] if etiket == "bayrak" else l[i]
            taban = c[i] * 0.92
            min_mes = max(0.6 * np.nan_to_num(atr[i]), c[i] * 0.015)
            st0 = max(min(ham, c[i] - min_mes), taban)
            ipos = (c[i], st0, st0, c[i] + 2 * (c[i] - st0), False, i, etiket)
            tr_gun += 1
    if ipos is not None:
        e, _, _, tgt, hit, ib, etiket = ipos
        rr = (c[-1] / e - 1) * 100
        out.append(_kayit(s[ib], e, c[-1], pc, etiket, r=0.5 * (tgt / e - 1) * 100 + 0.5 * rr if hit else rr)
                   | {"modul": etiket})
    return out


def _kay(x, k):
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def _rma_atr(h, l, c, n):
    pc = _kay(c, 1)
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return S._rma(tr, n)


# ───────────────────────── yüksek (Pine olduğu gibi) ─────────────────────────
def yuksek(x: pd.DataFrame, pc: float) -> list[dict]:
    s_all = _saat(x["timestamp"])
    x = x[s_all < 16.0]
    if len(x) < 40:
        return []
    s = _saat(x["timestamp"])
    dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000_000
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    Y.GUNLUK_MAX = 1
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, S.gostergeler(o, h, l, c, v), pc, int(dks[0]))
    if not idx:
        return []
    i = idx[0]
    r = YC._islem(o, h, l, c, s, i)
    if r is None:
        return []
    gun = (c[i] / pc - 1) * 100
    gir = s[i] >= 11.5 and gun <= 20 and r["kirmizi"] is not None and r["kirmizi"] <= 0.43
    k = _kayit(s[i], r["giris"], r["giris"], pc, "GİR" if gir else "ALMA", r=r["r"])
    return [k | {"gun": gun, "kapsam": True, "gir": gir}]


# ───────────────────────── gün işleme ─────────────────────────
def gun_isle(args) -> list[dict]:
    gun, tablo = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(tablo.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        t = tablo.loc[sym]
        pc = float(t["prev_close"])
        x = x.sort_values("timestamp")
        b = bes_dk(x[["timestamp", "open", "high", "low", "close", "volume"]])
        satirlar = [("swing5", r) for r in swing5(b, pc)]
        satirlar += [("gap_v1", r) for r in gap_avcisi(b, pc, t["ort_hacim"], t["dun_hacim"], 1)]
        satirlar += [("gap_v2", r) for r in gap_avcisi(b, pc, t["ort_hacim"], t["dun_hacim"], 2)]
        satirlar += [("momentum", r) for r in momentum(x, pc)]
        satirlar += [("yuksek", r) for r in yuksek(x, pc)]
        out += [{"strateji": k, "gun_tarih": gun, "sym": sym, **r} for k, r in satirlar]
    return out


# ───────────────────────── günlük swing (tüm piyasa) ─────────────────────────
def gunluk_swing(g: pd.DataFrame) -> list[dict]:
    out = []
    for sym, x in g.groupby("symbol", sort=False, observed=True):
        if len(x) < 60:
            continue
        o, h, l, c, v = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        gun = x["day"].to_numpy()
        dolar = _kay(_r(c * v, 20, "mean"), 1)
        gs = S.gostergeler(o, h, l, c, v)
        al = np.zeros(len(c), bool)
        for i, _ in S.al_sinyalleri(c, gs):
            al[i] = True
        for ad, sure in (("swing_gunluk", 20), ("v1_gunluk", None)):
            poz = None
            for i in range(len(c)):
                if poz is not None:
                    e, stop, ib = poz
                    neden = ("SAT" if c[i] < gs.vw[i] and c[i] < gs.e50[i] else
                             "STOP" if c[i] < stop else "SÜRE" if sure and i - ib >= sure else None)
                    if neden:
                        out.append({"strateji": ad, "gun_tarih": gun[ib], "sym": sym, "saat": 16.0, "giris": e,
                                    "r": (c[i] / e - 1) * 100, "neden": neden, "mal": MAL_GUNLUK, "kapsam": True,
                                    "tutma_gun": i - ib})
                        poz = None
                    continue
                if al[i] and c[i] >= 1 and dolar[i] >= 1e6:
                    poz = (c[i], c[i] - 1.5 * gs.atr[i], i)
            if poz is not None:
                e, _, ib = poz
                out.append({"strateji": ad, "gun_tarih": gun[ib], "sym": sym, "saat": 16.0, "giris": e,
                            "r": (c[-1] / e - 1) * 100, "neden": "AÇIK", "mal": MAL_GUNLUK, "kapsam": True,
                            "tutma_gun": len(c) - 1 - ib})
    return out


def main() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl").sort_values(["symbol", "day"]).reset_index(drop=True)
    grp = g.groupby("symbol", observed=True)["volume"]
    g["ort_hacim"] = grp.transform(lambda x: x.shift(1).rolling(20, min_periods=20).mean())
    g["dun_hacim"] = grp.shift(1)
    print("günlük swing…", flush=True)
    out = gunluk_swing(g)
    gd = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = []
    for p in sorted((VERI / "dk").glob("*.pkl")):
        gun = date.fromisoformat(p.stem)
        isler.append((gun, gd[gd["day"] == gun].drop_duplicates("symbol").set_index("symbol")[
            ["prev_close", "ort_hacim", "dun_hacim"]]))
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 25 == 0:
                print(f"{n}/{len(isler)} · {len(out)}", flush=True)
    t = pd.DataFrame(out)
    t["R"] = t["r"] - t["mal"]
    t.to_pickle(CIKTI)
    rapor(t)


def _ozet(t: pd.DataFrame, gun_sayisi: int) -> dict:
    gt = pd.to_datetime(t["gun_tarih"]).dt.date
    egitim, sinav = t[gt < SINAV], t[gt >= SINAV]
    ay = t.groupby(pd.to_datetime(t["gun_tarih"]).dt.to_period("M"))["R"].mean()
    kar, zar = t.loc[t["R"] > 0, "R"].sum(), -t.loc[t["R"] < 0, "R"].sum()
    return {"işlem": len(t), "gün başı": len(t) / gun_sayisi, "brüt ort": t["r"].mean(), "net ort": t["R"].mean(),
            "kazanma %": (t["R"] > 0).mean() * 100, "KF": kar / zar if zar else np.nan,
            "eğitim": egitim["R"].mean(), "sınav": sinav["R"].mean(),
            "artı ay": f"{(ay > 0).sum()}/{len(ay)}", "medyan": t["R"].median(),
            "en kötü %1": t["R"].quantile(0.01)}


def rapor(t: pd.DataFrame) -> None:
    gun_sayisi = 252
    satirlar = []
    sec = [("Çoklu Hisse Swing (1D, 20 gün)", t[t.strateji == "swing_gunluk"]),
           ("Çoklu Hisse v1 (1D, süresiz)", t[t.strateji == "v1_gunluk"]),
           ("Swing 5dk (gün≥%5 anında)", t[(t.strateji == "swing5") & t.kapsam]),
           ("Gap Avcısı v1 (GAP AL)", t[t.strateji == "gap_v1"]),
           ("Gap Avcısı v2/v3 — GAP AL", t[(t.strateji == "gap_v2") & (t.get("modul") == "GAP AL")]),
           ("Gap Avcısı v2/v3 — HACİM AL (gün≥%5)", t[(t.strateji == "gap_v2") & (t.get("modul") == "HACİM AL") & t.kapsam]),
           ("Momentum Avcısı 1dk", t[t.strateji == "momentum"]),
           ("yüksek (Pine olduğu gibi)", t[t.strateji == "yuksek"]),
           ("yüksek → GİR (gün≤20, 11:30+, kırmızı≤0,43)", t[(t.strateji == "yuksek") & (t.get("gir") == True)])]  # noqa: E712
    for ad, x in sec:
        if len(x):
            satirlar.append({"strateji": ad, **_ozet(x, gun_sayisi)})
    df = pd.DataFrame(satirlar).set_index("strateji")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        metin = str(df)
        mod = t[t.strateji == "momentum"].groupby("modul")["R"].agg(["count", "mean"])
        metin += "\n\nMomentum modülleri:\n" + str(mod)
        s5 = t[t.strateji == "swing5"]
        metin += ("\n\nSwing 5dk kapsam dışı (gün<%5, yanlı örnek) ort: "
                  f"{s5.loc[~s5.kapsam, 'R'].mean():.2f} ({(~s5.kapsam).sum()} işlem)")
        for st in ("swing5", "momentum", "yuksek"):
            x = t[(t.strateji == st) & t.kapsam]
            sa = pd.cut(x["saat"], [4, 9.5, 11.5, 14, 16.01], right=False,
                        labels=["04–09:30", "09:30–11:30", "11:30–14", "14–16"])
            metin += f"\n\n{st} saat dilimi:\n" + str(x.groupby(sa, observed=True)["R"].agg(["count", "mean"]))
    RAPOR.write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rapor":
        rapor(pd.read_pickle(CIKTI))
    else:
        main()
