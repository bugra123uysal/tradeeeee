import numpy as np

from sistem import radar as R


def _seri(n=80, son=2.4, son_hacim=5000.0):
    c = np.full(n, 2.0) + np.sin(np.arange(n)) * 0.01
    c[-3:] = [2.2, 2.3, son]
    v = np.full(n, 1000.0)
    v[-3:] = son_hacim
    o = np.concatenate([[c[0]], c[:-1]])
    return np.arange(n), o, np.maximum(o, c) + 0.001, np.minimum(o, c) - 0.001, c, v


def test_sinyale_yakin_hisse_tum_sartlari_saglar():
    dks, o, h, l, c, v = _seri()
    r = R.satir("NASDAQ:X", "X", dks, o, h, l, c, v, onceki=2.1, gun_bas_dk=0)
    assert r is not None and r.puan == 7 and r.eksik == ()
    assert round(r.gun, 1) == 14.3


def test_gun_araligi_disindaysa_eksik_yazilir_ve_listeye_girmez():
    dks, o, h, l, c, v = _seri()
    r = R.satir("NASDAQ:X", "X", dks, o, h, l, c, v, onceki=1.5, gun_bas_dk=0)    # gün +%60
    assert "gün aralığı" in r.eksik
    assert R.sirala([r]) == []


def test_sakin_hissede_puan_dusuk():
    n = 80
    c = np.full(n, 2.0) + np.sin(np.arange(n)) * 0.001
    v = np.full(n, 1000.0)
    r = R.satir("NASDAQ:Y", "Y", np.arange(n), c, c + 0.001, c - 0.001, c, v, onceki=1.85, gun_bas_dk=0)
    assert r.puan <= 3 and R.sirala([r]) == []


def test_az_mumda_none():
    dks, o, h, l, c, v = _seri(n=20)
    assert R.satir("NASDAQ:X", "X", dks, o, h, l, c, v, onceki=2.1, gun_bas_dk=0) is None


def test_sirala_puan_sonra_hacim():
    a = R.RadarSatiri("A", "", 1, 1.0, 10.0, 6, ("ivme",), 2.0)
    b = R.RadarSatiri("B", "", 1, 1.0, 10.0, 7, (), 1.0)
    c = R.RadarSatiri("C", "", 1, 1.0, 10.0, 6, ("ivme",), 3.0)
    d = R.RadarSatiri("D", "", 1, 1.0, 10.0, 4, ("ivme", "MACD > 0", "VWAP üstü"), 9.0)
    assert [r.sym for r in R.sirala([a, b, c, d])] == ["B", "C", "A"]          # MIN_PUAN 6: D (4) dışarıda


def test_takipci_radari_sinyali_olani_atlar_yakini_listeler():
    from sistem.devam_takip import Mumlar, Takipci
    dks, o, h, l, c, v = _seri()
    t = object.__new__(Takipci)
    t.mumlar, t.bilgi, t.onceki, t.yuksek, t.py_bitti = {}, {}, {}, [], {"NASDAQ:B"}
    for sym in ("NASDAQ:A", "NASDAQ:B"):
        m = Mumlar()
        for i in range(len(c)):
            m.alpaca_ekle(int(dks[i]) + 1000, o[i], h[i], l[i], c[i], v[i])
        t.mumlar[sym], t.onceki[sym] = m, 2.1
    t.gun_bas_dk = 1000
    t._radar_guncelle(1000 + len(c) - 1)
    assert [r.sym for r in t.radar] == ["NASDAQ:A"] and t.radar[0].puan == 7
