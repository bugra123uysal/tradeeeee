"""'Sade patlama' sinyali — sadece KAĞIT hesapta, mevcut 'yüksek' ile paralel deneme (30 Kas 2026).

backtest/sifirdan_geri.py (main_patlama), 1 yıl: Pine'daki BB/ADX kesişi, MACD ve BB genişliği şartları olmadan
aynı iskelet + aynı seçim → 10,7 işlem/gün +0,91/+1,14 (12/13 ay); aynı düzenekte Pine'lı GİR 5,3/gün +0,92/+0,96.
Canlıda da tutuyor mu diye kağıt hesapta paralel çalışır. Telegram'a GİTMEZ.

Sinyal (hisse başına günde 1, 11:30–15:30 NY arasındaki İLK mum):
  gün değişimi %GUN_MIN–GUN_MAX · son 5 mum ≥ +%MOM_MIN · hacim ≥ HACIM_KAT × önceki 30 mum ort.
  · kapanış seans VWAP'ı (09:30'dan) üstünde
Sonrası 'yüksek' ile aynı: 30 dk içinde −%5 limit → dolumda seçim (kırmızı ≤ 0,43) → yarı +5 / yarı +20 / −%8 / 16:00.
"""
from __future__ import annotations

import numpy as np

TUR = "SADE"
GUN_MIN, GUN_MAX = 5.0, 20.0
MOM_MIN = 2.0
HACIM_KAT = 2.0
HACIM_MUM = 30
# 04:00 NY'den dakika: 09:30 = 330, 11:30 = 450, 15:30 = 690
SEANS_BAS_DK, PENCERE_BAS_DK, PENCERE_SON_DK = 330, 450, 690


def sade_sinyali(dks, c, v, onceki: float | None, gun_bas_dk: int) -> int | None:
    """Günün ilk 'sade patlama' mum indeksi (11:30 ≤ mum < 15:30 NY). Yoksa None.
    dks: epoch dakika (artan) · gun_bas_dk: bugün 04:00 NY epoch dakika."""
    if not onceki or len(c) < HACIM_MUM + 6:
        return None
    dks, c, v = np.asarray(dks), np.asarray(c, float), np.asarray(v, float)
    seans = dks >= gun_bas_dk + SEANS_BAS_DK
    pv, vv = np.cumsum(np.where(seans, c * v, 0.0)), np.cumsum(np.where(seans, v, 0.0))
    aday = np.nonzero((dks >= gun_bas_dk + PENCERE_BAS_DK) & (dks < gun_bas_dk + PENCERE_SON_DK))[0]
    for i in aday:
        if i < HACIM_MUM or vv[i] <= 0:
            continue
        gun = (c[i] / onceki - 1) * 100
        if not GUN_MIN <= gun <= GUN_MAX:
            continue
        if (c[i] / c[i - 5] - 1) * 100 < MOM_MIN:
            continue
        ort = v[i - HACIM_MUM:i].mean()
        if ort <= 0 or v[i] < HACIM_KAT * ort:
            continue
        if c[i] <= pv[i] / vv[i]:
            continue
        return int(i)
    return None
