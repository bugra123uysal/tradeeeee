"""Parabolik yükseliş → V olasılığı (12 Ara 2026).

Kullanıcı: "parabolik yükselişte V yapıyor; 'parabolik yükseldi, V yapabilir' diye tespit edebilir miyiz?"
Soru: parabolik an tespit edildikten sonra V (tepeden ≥ %D düşüş + geri dönüş) normal büyük yükselişlere göre
daha sık mı geliyor? Değilse uyarının bilgi değeri yoktur.

Parabolik an (09:35–14:30, ilk sağlandığı mum, kapanışa göre):
  gun    günün tepesi önceki kapanışa göre ≥ G
  hiz    son 15 mumda kapanış ≥ +S %
  uzak   kapanış seans VWAP'ının ≥ E % üstünde
  ivme   son 5 mumun dakika başı artışı ≥ önceki 10 mumunkinin 1,5 katı (hızlanma)
  tepe   kapanış günün tepesine %3 içinde
Taban (kıyas): aynı hisse-günde gün ilk kez ≥ G olduğu an (parabolik şart yok).

Sonuç (olaydan sonra, 1 dk KAPANIŞLARLA — iğneler sayılmaz):
  dus     60 dk içinde fiyat olaydan beri görülen tepeden ≥ %D düşer
  v_yari  düşüşten sonra kaybın ≥ yarısı geri alınır (15:59'a kadar)
  v_tam   düşüşten sonra eski tepe geri görülür
  derin   düşüşün dibi tepeden ne kadar aşağıda (V dibi bölgesi)

    py -m backtest.parabolik_v
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
RAPOR = KOK / "sonuc" / "parabolik_v.txt"
SINAV = "2026-06-11"
BAS, SON_OLAY, KAPANIS = 9 * 60 + 35, 14 * 60 + 30, 15 * 60 + 59
PENCERE = 60                       # düşüş bu kadar dakika içinde gelmeli
MIN_SURE = 3                       # düşüş tepeden en az bu kadar dk sonra (tek mum çöküşü değil)
TEPE_YAKIN = 3.0
G_LIST = [20, 30, 50]
S_LIST = [0, 10, 20]               # 0 = şart yok
E_LIST = [0, 10, 20]
IVME_LIST = [False, True]
D_LIST = [10, 15]


def _onceki(x: np.ndarray, k: int) -> np.ndarray:
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def _tepe_indeks(x: np.ndarray) -> np.ndarray:
    """Her an için o ana kadarki en yüksek değerin indeksi."""
    i = np.arange(len(x))
    yeni = np.r_[True, x[1:] > np.maximum.accumulate(x)[:-1]]
    return np.maximum.accumulate(np.where(yeni, i, 0))


def sonuc(dks, c, t0: int, D: float, son: int) -> dict:
    """t0 mumundan sonra V ölçümü, KAPANIŞLARLA (1 dk iğneleri V sayılmasın).
    Düşüş: PENCERE dk içinde kapanış, olaydan beri en yüksek kapanışın ≥ %D altında ve o tepeden ≥ MIN_SURE dk sonra.
    v_yari: dipten sonra kaybın yarısı kapanışla geri · v_tam: tepe kapanışı yeniden görülür (15:59'a kadar)."""
    ust = min(son, int(np.searchsorted(dks, dks[t0] + PENCERE, side="right")) - 1)
    pen = c[t0:ust + 1]
    tepe = np.maximum.accumulate(pen)
    tepe_dk = dks[t0:ust + 1][_tepe_indeks(pen)]
    dus = np.flatnonzero((pen <= tepe * (1 - D / 100)) & (dks[t0:ust + 1] - tepe_dk >= MIN_SURE))
    if not len(dus):
        return {"dus": False, "v_yari": False, "v_tam": False, "derin": np.nan, "dus_dk": np.nan, "v_dk": np.nan}
    k = t0 + int(dus[0])
    P = float(tepe[dus[0]])
    geri = np.flatnonzero(c[k + 1:son + 1] >= P)
    bitis = k + 1 + int(geri[0]) if len(geri) else son
    b = k + int(np.argmin(c[k:bitis + 1]))
    dip = float(c[b])
    v_yari = bool((c[b + 1:son + 1] >= dip + (P - dip) / 2).any())
    return {"dus": True, "v_yari": v_yari, "v_tam": bool(len(geri)), "derin": (1 - dip / P) * 100,
            "dus_dk": float(dks[k] - dks[t0]), "v_dk": float(dks[bitis] - dks[b]) if len(geri) else np.nan}


def hisse_gun(dks, h, l, c, v, pc: float, gun: str, sym: str) -> list[dict]:
    tp = (h + l + c) / 3
    vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
    runH = np.maximum.accumulate(h)
    son = int(np.searchsorted(dks, KAPANIS, side="right")) - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        gun_tepe = (runH / pc - 1) * 100
        hiz = (c / _onceki(c, 15) - 1) * 100
        uzak = (c / vw - 1) * 100
        son5 = (c / _onceki(c, 5) - 1) / 5
        onc10 = (_onceki(c, 5) / _onceki(c, 15) - 1) / 10
        ivme = (son5 > 0) & (son5 >= 1.5 * np.maximum(onc10, 0))
        tepede = c >= runH * (1 - TEPE_YAKIN / 100)
    zaman = (dks >= BAS) & (dks <= SON_OLAY)
    dolar = c * v
    out = []
    for G in G_LIST:
        tab = np.flatnonzero(zaman & (gun_tepe >= G))
        if not len(tab):
            continue
        for S, E, IV in product(S_LIST, E_LIST, IVME_LIST):
            if S == 0 and E == 0 and not IV:
                idx = tab           # taban
            else:
                m = zaman & (gun_tepe >= G) & tepede & (hiz >= S) & (uzak >= E)
                if IV:
                    m &= ivme
                idx = np.flatnonzero(m)
            if not len(idx):
                continue
            t0 = int(idx[0])
            for D in D_LIST:
                r = sonuc(dks, c, t0, D, son)
                out.append({"gun": gun, "sym": sym, "G": G, "S": S, "E": E, "ivme": IV, "D": D,
                            "saat": dks[t0] / 60, "fiyat": float(c[t0]), "gun_deg": float(gun_tepe[t0]),
                            "dolar30": float(dolar[max(0, t0 - 30):t0 + 1].sum()), **r})
    return out


def gun_isle(args) -> list[dict]:
    p, onceki = args
    gun = p.stem
    d = pd.read_pickle(p)
    d["dk"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).to_numpy()
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        pc = onceki.get((sym, gun))
        if not pc or np.isnan(pc) or g.high.max() / pc - 1 < min(G_LIST) / 100:
            continue
        g = g[g.dk <= KAPANIS]
        if len(g) < 30:
            continue
        out += hisse_gun(g.dk.to_numpy(), g.high.to_numpy(), g.low.to_numpy(), g.close.to_numpy(),
                         g.volume.to_numpy().astype(float), float(pc), gun, sym)
    return out


def _ozet(t: pd.DataFrame, kol: list[str]) -> pd.DataFrame:
    t = t.assign(sinav=t.gun >= SINAV, vy_d=np.where(t.dus, t.v_yari, np.nan), vt_d=np.where(t.dus, t.v_tam, np.nan))
    g = t.groupby(kol)
    s = g.agg(n=("dus", "size"), dus=("dus", "mean"), v_yari=("v_yari", "mean"), v_tam=("v_tam", "mean"),
              yari_dus=("vy_d", "mean"), tam_dus=("vt_d", "mean"), derin_med=("derin", "median"))
    s["v_yari_eg"] = t[~t.sinav].groupby(kol)["v_yari"].mean()
    s["v_yari_sn"] = t[t.sinav].groupby(kol)["v_yari"].mean()
    for k in ("dus", "v_yari", "v_tam", "yari_dus", "tam_dus", "v_yari_eg", "v_yari_sn"):
        s[k] = s[k] * 100
    s["gunde"] = s.n / t.gun.nunique()
    return s.round(1)


def rapor(t: pd.DataFrame) -> str:
    kol = ["G", "S", "E", "ivme", "D"]
    s = _ozet(t, kol).reset_index()
    taban = s[(s.S == 0) & (s.E == 0) & (~s.ivme)].set_index(["G", "D"])
    s["fark_yari"] = s.apply(lambda r: r.v_yari - taban.loc[(r.G, r.D), "v_yari"], axis=1).round(1)
    out = [f"Parabolik → V testi — {t.gun.min()} … {t.gun.max()} ({t.gun.nunique()} gün)",
           "Oranlar %: dus = 60 dk içinde tepeden ≥D düşüş · v_yari = düşüş + kaybın yarısı geri · v_tam = düşüş + eski tepe",
           "yari_dus / tam_dus = düşüş GELDİYSE geri dönme oranı · fark_yari = v_yari − taban (aynı G, D)", "",
           "== TABAN (gün ilk kez ≥ G, parabolik şart yok) =="]
    out.append(taban.reset_index().drop(columns=["S", "E", "ivme"]).to_string(index=False))
    for D in D_LIST:
        out += ["", f"== Tüm parabolik tanımlar · D={D} (v_yari'ye göre) =="]
        x = s[(s.D == D) & ~((s.S == 0) & (s.E == 0) & (~s.ivme))].sort_values("v_yari", ascending=False)
        out.append(x.drop(columns=["D"]).to_string(index=False))
    return "\n".join(out)


def kirilim(t: pd.DataFrame, G: int, S: int, E: int, IV: bool, D: int) -> str:
    x = t[(t.G == G) & (t.S == S) & (t.E == E) & (t.ivme == IV) & (t.D == D)]
    out = [f"", f"== Seçilen tanım G{G} S{S} E{E} ivme={IV} D{D} — kırılımlar (n={len(x)}) =="]
    bant = {"fiyat": pd.cut(x.fiyat, [0, 1, 2, 5, 1e9], labels=["<1$", "1–2$", "2–5$", "5$+"]),
            "dolar30": pd.cut(x.dolar30, [-1, 200e3, 1e6, 5e6, 1e13], labels=["<200k", "200k–1M", "1–5M", "5M+"]),
            "saat": pd.cut(x.saat, [9.5, 10.5, 11.5, 13, 14.6]),
            "gun_deg": pd.cut(x.gun_deg, [0, 50, 100, 200, 1e6], labels=["<50", "50–100", "100–200", "200+"])}
    for ad, b in bant.items():
        y = x.groupby(b, observed=True).agg(n=("dus", "size"), dus=("dus", "mean"), v_yari=("v_yari", "mean"),
                                            v_tam=("v_tam", "mean"))
        out += [f"  {ad}:", (y.assign(dus=y.dus * 100, v_yari=y.v_yari * 100, v_tam=y.v_tam * 100)).round(1).to_string()]
    d = x[x.dus]
    if len(d):
        out.append(f"  düşüş gelenlerde: düşüş olaydan medyan {d.dus_dk.median():.0f} dk sonra · dip tepeden "
                   f"medyan −%{d.derin.median():.1f} (çeyrekler −%{d.derin.quantile(.25):.1f} … −%{d.derin.quantile(.75):.1f})"
                   f" · V tamamlananlarda dipten tepeye medyan {d.v_dk.median():.0f} dk")
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pkl = KOK / "sonuc" / "parabolik_v.pkl"
    if "rapor" in sys.argv and pkl.exists():
        t = pd.read_pickle(pkl)
    else:
        gunluk = pd.read_pickle(VERI / "gunluk.pkl")
        onceki = {(s, str(d)): pc for s, d, pc in zip(gunluk.symbol, gunluk.day, gunluk.prev_close)}
        dosyalar = sorted((VERI / "dk").glob("*.pkl"))
        with ProcessPoolExecutor() as ex:
            satir = [r for parca in ex.map(gun_isle, [(p, onceki) for p in dosyalar], chunksize=4) for r in parca]
        t = pd.DataFrame(satir)
        t.to_pickle(pkl)
    txt = rapor(t)
    for sec in [a for a in sys.argv[1:] if a.startswith("G")]:
        G, S, E, IV, D = sec[1:].split(",")
        txt += "\n" + kirilim(t, int(G), int(S), int(E), IV == "1", int(D))
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
