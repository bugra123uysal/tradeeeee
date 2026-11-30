"""GİR öncelik etiketi (saat ≥ 12:30 NY ve ATR ≥ %1) + Alpaca bozuk sembol düzeltmesi (29 Kas 2026)."""
from datetime import datetime

import numpy as np
import requests

from sistem import bildirim as B
from sistem import devam_takip as D
from sistem import geri_al as G
from sistem import yuksek as Y


def _dk(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=Y.NY).timestamp() // 60)


def _gs(saat: str, atr: float | None) -> G.GeriSinyal:
    return G.GeriSinyal("NASDAQ:ABC", "", "PY", _dk(f"2026-11-20 {saat}"), 2.0, 12.0, seviye=1.9, atr_y=atr)


def test_oncelik_guclu_ogleden_sonra_ve_oynak():
    guclu, neden = Y.oncelik(_gs("13:05", 1.6))
    assert guclu is True and neden == []


def test_oncelik_zayif_erken_saat():
    guclu, neden = Y.oncelik(_gs("11:45", 1.6))
    assert guclu is False and any("12:30" in n for n in neden)


def test_oncelik_zayif_dusuk_atr():
    guclu, neden = Y.oncelik(_gs("14:00", 0.7))
    assert guclu is False and any("ATR" in n for n in neden)


def test_oncelik_atr_bilinmiyorsa_karar_yok():
    assert Y.oncelik(_gs("14:00", None)) == (None, [])


def test_atr_yuzde_sinyal_mumunda():
    c = np.linspace(1.0, 1.2, 80)
    atr = Y.atr_yuzde(c + 0.01, c - 0.01, c, c + 0.0, np.full(80, 1000.0))
    assert atr is not None and 1.0 < atr < 3.0
    assert Y.atr_yuzde(c[:5], c[:5], c[:5], c[:5], c[:5]) is None


def test_gir_mesajinda_oncelik():
    x = _gs("13:05", 1.6)
    x.durum, x.dolum_dk, x.dolum_fiyat, x.karar = "al", x.al_dk + 10, 1.9, True
    assert "⭐ GÜÇLÜ" in B.gir_mesaji(x)
    x.atr_y = 0.6
    m = B.gir_mesaji(x)
    assert "zayıf" in m and "ATR" in m


class _Yanit:
    def __init__(self, kod: int, govde: dict):
        self.status_code, self._g = kod, govde

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self) -> dict:
        return self._g


def test_alpaca_bozuk_sembolu_atlar_ve_diger_parcalara_devam_eder(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setattr(D, "ALPACA_PARCA", 2)
    istenen = []

    def sahte_get(url, params, headers, timeout):
        semboller = params["symbols"].split(",")
        istenen.append(semboller)
        if "BOZ" in semboller:
            return _Yanit(400, {})
        return _Yanit(200, {"bars": {s: [{"t": "x"}] for s in semboller}})

    monkeypatch.setattr(D.requests, "get", sahte_get)
    out = D.alpaca_mumlar(["AAA", "ETI/P", "BOZ", "CCC", "DDD"], datetime(2026, 11, 20))
    assert all("ETI/P" not in s for s in istenen)
    assert set(out) == {"AAA", "CCC", "DDD"}
