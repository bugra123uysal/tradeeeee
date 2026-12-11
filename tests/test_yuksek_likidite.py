"""GİR likidite bilgisi (10 Ara 2026): sinyal öncesi 30 mum ort. $/dk, pozisyon ≤ ~1 dk hacim; eleme yok."""
from datetime import datetime

import numpy as np

from sistem import bildirim as B
from sistem import geri_al as G
from sistem import yuksek as Y


def _gir(dk_dolar: float | None) -> G.GeriSinyal:
    al = int(datetime(2026, 11, 20, 13, 5, tzinfo=Y.NY).timestamp() // 60)
    x = G.GeriSinyal("NASDAQ:ABC", "", "PY", al, 2.0, 12.0, seviye=1.9, atr_y=1.6, dk_dolar=dk_dolar)
    x.durum, x.dolum_dk, x.dolum_fiyat, x.karar = "al", al + 10, 1.9, True
    return x


def test_dk_dolar_sinyal_mumu_haric_30_mum():
    c = np.full(40, 2.0)
    v = np.r_[np.full(39, 500.0), 99999.0]       # sinyal mumunun hacmi sayılmaz
    assert Y.dk_dolar(c, v) == 1000.0


def test_az_mumda_bilinmiyor():
    assert Y.dk_dolar(np.ones(30), np.ones(30)) is None


def test_ince_hissede_uyari_ve_pozisyon_tavani():
    m = B.gir_mesaji(_gir(750.0))
    assert "⚠ ince Likidite" in m and "750 $" in m


def test_kalin_hissede_uyari_yok():
    m = B.gir_mesaji(_gir(8000.0))
    assert "Likidite: dakikada ~8,000 $" in m and "⚠ ince" not in m


def test_bilinmiyorsa_satir_yok():
    assert "Likidite" not in B.gir_mesaji(_gir(None))
