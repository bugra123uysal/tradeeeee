"""'Sade patlama' (sistem/sade.py) — sinyal kuralı, takipçiye ekleme ve ayrı kağıt hesap (30 Kas 2026)."""
import time as _time
from datetime import datetime

import numpy as np
import pytest

from sistem import geri_al as G
from sistem import kagit as K
from sistem import sade as SD
from sistem.devam_takip import Mumlar, Takipci
from sistem.liste_yenile import NY

GUN_BAS = int(datetime(2026, 11, 6, 4, 0, tzinfo=NY).timestamp() // 60)


def _seri(patlama_dk: int, onceki: float = 2.0, fiyat: float = 2.2, son_mom: float = 0.03, hacim_kat: float = 3.0,
          vwap_alti: bool = False):
    """09:00'dan patlama_dk + 5'e kadar sakin seri (gün +%10); patlama mumunda son 5 mum +son_mom ve hacim çarpanı."""
    dks = np.arange(GUN_BAS + 300, GUN_BAS + patlama_dk + 6)
    c = np.full(len(dks), fiyat)
    v = np.full(len(dks), 1000.0)
    if vwap_alti:
        c[:] = fiyat * 1.2                         # gün boyu daha yüksek işlem → VWAP patlama fiyatının üstünde
        v[:] = 100_000.0
    i = int(np.searchsorted(dks, GUN_BAS + patlama_dk))
    c[i - 5:i] = fiyat
    c[i] = fiyat * (1 + son_mom)
    v[i] = 1000.0 * hacim_kat if not vwap_alti else 100_000.0 * hacim_kat
    return dks, c, v, onceki, i


def test_ogleden_sonra_patlama_bulunur():
    dks, c, v, pc, i = _seri(SD.PENCERE_BAS_DK + 30)        # 12:00
    assert SD.sade_sinyali(dks, c, v, pc, GUN_BAS) == i


def test_1130_oncesi_patlama_sayilmaz():
    dks, c, v, pc, _ = _seri(SD.PENCERE_BAS_DK - 30)        # 11:00
    assert SD.sade_sinyali(dks, c, v, pc, GUN_BAS) is None


@pytest.mark.parametrize("ayar", [{"onceki": 1.5},             # gün > %20
                                  {"son_mom": 0.01},           # son 5 mum < %2
                                  {"hacim_kat": 1.5},          # hacim < 2×
                                  {"vwap_alti": True}])        # VWAP altında
def test_sart_bozulunca_sinyal_yok(ayar):
    dks, c, v, pc, _ = _seri(SD.PENCERE_BAS_DK + 30, **ayar)
    assert SD.sade_sinyali(dks, c, v, pc, GUN_BAS) is None


def _takipci(dks, c, v, onceki) -> Takipci:
    t = object.__new__(Takipci)
    m = Mumlar()
    for d, ci, vi in zip(dks, c, v):
        m.alpaca_ekle(int(d), ci, ci, ci, ci, vi)
    t.mumlar, t.yuksek, t.sade, t.onceki, t.bilgi = {"NASDAQ:X": m}, [], [], {"NASDAQ:X": onceki}, {}
    t.gun_bas_dk, t.py_bitti, t.sade_bitti = GUN_BAS, set(), set()
    return t


def test_takipci_taze_sade_sinyali_ekler_bir_kez(monkeypatch):
    dks, c, v, pc, i = _seri(SD.PENCERE_BAS_DK + 30)
    t = _takipci(dks, c, v, pc)
    son = int(dks[-1])
    monkeypatch.setattr(_time, "time", lambda: (son + 1) * 60.0)
    t._sade_sinyal("NASDAQ:X", son)
    t._sade_sinyal("NASDAQ:X", son)
    assert len(t.sade) == 1 and t.sade[0].tur == SD.TUR and t.sade[0].al_dk == int(dks[i])
    assert t.sade[0].seviye == round(float(c[i]) * 0.95, 6) and t.yuksek == []


def test_takipci_gec_gorulen_sade_sinyali_eklemez():
    dks, c, v, pc, _ = _seri(SD.PENCERE_BAS_DK + 30)
    t = _takipci(dks, c, v, pc)
    t._sade_sinyal("NASDAQ:X", int(dks[-1]) + 40)            # 40 dk sonra: geri çekilme penceresi geçti
    assert t.sade == [] and "NASDAQ:X" in t.sade_bitti


class _Api:
    def __init__(self):
        self.emirler = {}

    def __call__(self, yontem, yol, **kw):
        if yol == "/account":
            return {"account_number": "PA1"}
        if yontem == "POST":
            oid = f"o{len(self.emirler) + 1}"
            self.emirler[oid] = {"status": "new", **kw["json"]}
            return {"id": oid}
        return self.emirler.get(yol.split("/")[-1], {"status": "new"})


@pytest.fixture
def sade_hesap(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(K.KagitHesap, "_istek", lambda self, *a, **kw: api(*a, **kw))
    monkeypatch.setattr(K.KagitHesap, "_kota", lambda self, sym: (None, None))
    monkeypatch.setenv("KAGIT_ACIK", "1")
    h = K.KagitHesap(tmp_path / "kagit_sade.json", turler=(SD.TUR,), onek="KAGIT_SADE")
    h.yukle("2026-11-06")
    return h, api


def _sinyal(tur: str, sym="NASDAQ:ABC") -> G.GeriSinyal:
    simdi = datetime.now(NY).replace(hour=12, minute=0)
    al_dk = int(_time.time() // 60) - 1
    x = G.GeriSinyal(sym, "", tur, al_dk, 2.0, 10.0, seviye=1.9)
    return x, simdi


def test_sade_hesabi_sadece_sade_sinyallerini_isler(sade_hesap, monkeypatch):
    h, api = sade_hesap
    s_sade, simdi = _sinyal(SD.TUR, "NASDAQ:A")
    s_tv, _ = _sinyal("TV", "NASDAQ:B")
    monkeypatch.setattr(K.Y, "alma_nedeni", lambda *a, **k: None)
    h.adim([s_sade, s_tv], {}, simdi)
    assert [x.sym for x in h.islemler] == ["NASDAQ:A"] and h.aktif("NASDAQ:A")


def test_engel_varsa_ayni_hisseye_emir_verilmez(sade_hesap, monkeypatch):
    h, api = sade_hesap
    h.engel = lambda sym: sym == "NASDAQ:A"
    s, simdi = _sinyal(SD.TUR, "NASDAQ:A")
    monkeypatch.setattr(K.Y, "alma_nedeni", lambda *a, **k: None)
    h.adim([s], {}, simdi)
    assert h.islemler == [] and api.emirler == {}


def test_sade_ayarlari_kendi_onekinden_okunur(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGIT_ACIK", "0")
    monkeypatch.setenv("KAGIT_USD", "1000")
    monkeypatch.setenv("KAGIT_SADE_USD", "500")
    h = K.KagitHesap(tmp_path / "k.json", turler=(SD.TUR,), onek="KAGIT_SADE")
    assert h.usd == 500.0 and h.acik is False
