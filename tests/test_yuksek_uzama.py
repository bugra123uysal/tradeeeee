"""GİR 'aşırı uzamış' uyarısı (30 Kas 2026): EMA50'den > %13 · BB > %19 · son 10 mum aralığı > %3 → uyarı, eleme yok."""
from datetime import datetime

import numpy as np

from sistem import bildirim as B
from sistem import geri_al as G
from sistem import yuksek as Y


def _dk(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=Y.NY).timestamp() // 60)


def _gir(uzama: str | None) -> G.GeriSinyal:
    x = G.GeriSinyal("NASDAQ:ABC", "", "PY", _dk("2026-11-20 13:05"), 2.0, 12.0, seviye=1.9, atr_y=1.6, uzama=uzama)
    x.durum, x.dolum_dk, x.dolum_fiyat, x.karar = "al", x.al_dk + 10, 1.9, True
    return x


def test_sakin_yukselis_uzamis_degil():
    c = np.linspace(1.0, 1.05, 80)
    assert Y.uzama(c + 0.002, c - 0.002, c) == ""


def test_dikine_kosu_uzamis():
    c = np.r_[np.full(60, 1.0), np.linspace(1.0, 1.4, 20)]
    neden = Y.uzama(c + 0.03, c - 0.03, c)
    assert "EMA50" in neden and "BB" in neden and "mum" in neden


def test_az_mumda_bilinmiyor():
    c = np.ones(10)
    assert Y.uzama(c, c, c) is None


def test_gir_mesajinda_uzama_uyarisi():
    assert "⚠ aşırı uzamış" in B.gir_mesaji(_gir("EMA50'den %15 uzak"))
    assert "aşırı uzamış" not in B.gir_mesaji(_gir(""))
    assert "aşırı uzamış" not in B.gir_mesaji(_gir(None))
