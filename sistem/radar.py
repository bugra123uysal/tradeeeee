"""EARLY radar — 'yüksek' sinyali gelmeden önce ona YAKLAŞAN hisseler (11 Ara 2026).

Takipçinin tüm piyasa taramasındaki (gün > %5, 0,2–40 $) her hisse için son kapanmış mumda 'yüksek' şartlarından
kaçının şimdiden sağlandığına bakılır. Sinyal/GİR değildir, sadece izleme listesi: grafik açmadan "hangisi
sinyale yakın" görülsün.

1 yıl (backtest/radar_test.py, 252 gün, 09:45–15:30 her 5 dk, gün %5–20, sinyalden önceki anlar):
  puan 7: sonraki 30 dk'da yüksek sinyali %14 (taban %2,7 → 5,2×) · puan 6: %10,5 (3,8×) · puan ≤ 4: tabandan kötü.
  Puan ≥ 6 → aynı anda ~6 hisse; GİR olan sinyallerin %50'si sinyalden medyan 30 dk ÖNCE radarda.
  Radar hissesini HEMEN almak kârsız: 30 dk sonraki kapanış ort. −%0,1 → giriş yine yüksek + −%5 geri çekilme.

Durum şartları (yüksek ile aynı eşikler, sistem/yuksek.py):
  gun   gün değişimi %GUN_MIN–FILTRE_GUN_MAX (GİR olabilecek aralık)
  vwap  kapanış seans VWAP'ı üstünde
  macd  MACD histogramı > 0
  bbw   Bollinger genişliği ≥ %BBW_MIN
  ust   kapanış BB üst bandına %YAKIN_BB içinde (BB kesişi tetiğine yakın) VEYA ADX > ADX_YAKIN ve +DI > −DI
  mom   son 5 mum ≥ +%(MOM_MIN / 2)  (ivme başlıyor)
  hacim son 5 mum ort. hacmi ≥ HACIM_YAKIN × önceki 30 mum ort.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sinyal as S
from . import yuksek as Y

YAKIN_BB = 2.0
ADX_YAKIN = 20.0
HACIM_YAKIN = 1.5
SART_ADLARI = {"gun": "gün aralığı", "vwap": "VWAP üstü", "macd": "MACD > 0", "bbw": "BB geniş",
               "ust": "BB üstü / ADX yakın", "mom": "ivme", "hacim": "hacim artıyor"}
MIN_PUAN = 6            # siteye en az bu kadar şart (1 yıl: ≥6 → 3,8–5,2× sinyal olasılığı; 5 → 1,6×)
EN_COK = 30


@dataclass(frozen=True)
class RadarSatiri:
    sym: str
    ad: str
    dk: int                       # değerlendirilen mum (epoch dakika)
    fiyat: float
    gun: float
    puan: int
    eksik: tuple[str, ...] = field(default_factory=tuple)
    hacim_kat: float | None = None
    bb_uzak: float | None = None  # kapanışın BB üst bandına uzaklığı % (negatif = altında)


def _onceki(x: np.ndarray, k: int = 1) -> np.ndarray:
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def sartlar_dizi(dks, o, h, l, c, v, g: S.Gostergeler, onceki: float, gun_bas_dk: int) -> dict[str, np.ndarray]:
    """Her mum için radar şartları (bugünden önceki ve ısınmamış mumlar False). backtest/radar_test.py de kullanır."""
    n = len(c)
    bas = int(np.searchsorted(dks, gun_bas_dk))
    gecerli = (np.arange(n) >= max(bas, 35))
    mid = S.sma(c, S.BB_LEN)
    vwap = np.full(n, np.nan)
    vwap[bas:] = np.cumsum(c[bas:] * v[bas:]) / np.maximum(np.cumsum(v[bas:]), 1e-9)
    gun_ust = Y.FILTRE_GUN_MAX if Y.FILTRE_GUN_MAX is not None else Y.GUN_MAX
    with np.errstate(invalid="ignore", divide="ignore"):
        bbw = (g.bb_up - mid) * 2 / mid * 100
        bb_uzak = (c / g.bb_up - 1) * 100
        gun = (c / onceki - 1) * 100
        v5 = S.sma(v, 5)
        ort30 = _onceki(S.sma(v, 30), 5)
        f = {
            "gun": (gun >= Y.GUN_MIN) & (gun <= gun_ust),
            "vwap": c > vwap,
            "macd": (g.macd - g.macd_sig) > 0,
            "bbw": bbw >= Y.BBW_MIN,
            "ust": (bb_uzak >= -YAKIN_BB) | ((g.adx > ADX_YAKIN) & (g.dip > g.dim)),
            "mom": (c / _onceki(c, 5) - 1) * 100 >= Y.MOM_MIN / 2,
            "hacim": (ort30 > 0) & (v5 >= HACIM_YAKIN * ort30),
        }
    return {k: np.nan_to_num(x, nan=0).astype(bool) & gecerli for k, x in f.items()}


def sartlar(dks, o, h, l, c, v, g: S.Gostergeler, onceki: float, gun_bas_dk: int) -> dict[str, bool] | None:
    """Son mumda radar şartları. Yetersiz veri → None."""
    bas = int(np.searchsorted(dks, gun_bas_dk))
    if not onceki or len(c) - bas < 6 or len(c) < 36:
        return None
    return {k: bool(x[-1]) for k, x in sartlar_dizi(dks, o, h, l, c, v, g, onceki, gun_bas_dk).items()}


def satir(sym: str, ad: str, dks, o, h, l, c, v, onceki: float, gun_bas_dk: int) -> RadarSatiri | None:
    g = S.gostergeler(o, h, l, c, v)
    s = sartlar(dks, o, h, l, c, v, g, onceki, gun_bas_dk)
    if s is None:
        return None
    i = len(c) - 1
    ort30 = v[i - 34:i - 4].mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        bb_uzak = float((c[i] / g.bb_up[i] - 1) * 100)
    return RadarSatiri(sym, ad, int(dks[i]), float(c[i]), float((c[i] / onceki - 1) * 100), sum(s.values()),
                       tuple(SART_ADLARI[k] for k, ok in s.items() if not ok),
                       float(v[i - 4:i + 1].mean() / ort30) if ort30 > 0 else None,
                       bb_uzak if np.isfinite(bb_uzak) else None)


def sirala(satirlar: list[RadarSatiri]) -> list[RadarSatiri]:
    """MIN_PUAN ve üstü, gün aralığı içindekiler; puan ↓, sonra hacim katı ↓. En çok EN_COK."""
    uygun = [r for r in satirlar if r.puan >= MIN_PUAN and SART_ADLARI["gun"] not in r.eksik]
    return sorted(uygun, key=lambda r: (-r.puan, -(r.hacim_kat or 0)))[:EN_COK]
