"""Parabolik → V: tespit edilen parabolik andan sonra DERİN limitle almak kârlı mı? (12 Ara 2026)

backtest/parabolik_v.py: parabolikten sonra 60 dk içinde ≥%10 düşüş %85–96, dip tepeden medyan −%22…−%33,
ama düşüşten sonra tam V sadece ~%35–45. Burada: olaydan sonraki tepe P'den −X% seviyeye limit (dolum: seviyenin
%0,5 altına inmeli), olaydan en geç PENCERE dk ve 15:00'e kadar. Çıkış: stop / hedef / 15:59. Maliyet 0,7.

    py -m backtest.parabolik_v_islem
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .parabolik_v import (BAS, KAPANIS, PENCERE, SINAV, SON_OLAY, TEPE_YAKIN, VERI, _onceki)

KOK = Path(__file__).parent
RAPOR = KOK / "sonuc" / "parabolik_v_islem.txt"
MALIYET = 0.7
DOLUM_ALTI = 0.5
SON_GIRIS = 15 * 60
TANIMLAR = {"G30 S10 E10 ivme": (30, 10, 10, True), "G30 S20 E20": (30, 20, 20, False),
            "G50 S20 E20": (50, 20, 20, False)}
X_LIST = [10, 15, 20, 25, 30]
CIKISLAR = [(8, "+10"), (10, "+15"), (8, "tepe"), (15, "yari")]


def olay(dks, h, l, c, v, pc: float, G, S, E, IV) -> int | None:
    vw = np.cumsum((h + l + c) / 3 * v) / np.maximum(np.cumsum(v), 1)
    runH = np.maximum.accumulate(h)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = ((dks >= BAS) & (dks <= SON_OLAY) & ((runH / pc - 1) * 100 >= G) & (c >= runH * (1 - TEPE_YAKIN / 100))
             & ((c / _onceki(c, 15) - 1) * 100 >= S) & ((c / vw - 1) * 100 >= E))
        if IV:
            son5 = (c / _onceki(c, 5) - 1) / 5
            onc10 = (_onceki(c, 5) / _onceki(c, 15) - 1) / 10
            m &= (son5 > 0) & (son5 >= 1.5 * np.maximum(onc10, 0))
    idx = np.flatnonzero(m)
    return int(idx[0]) if len(idx) else None


def islem(dks, o, h, l, c, t0: int, X: float, stop_p: float, hedef: str, son: int) -> tuple[float, float] | None:
    """(net getiri, alış mumu dakikası) ya da dolmadıysa None."""
    ust = min(int(np.searchsorted(dks, dks[t0] + PENCERE, side="right")) - 1,
              int(np.searchsorted(dks, SON_GIRIS, side="right")) - 1)
    P = h[t0]
    for j in range(t0 + 1, ust + 1):
        seviye = P * (1 - X / 100)
        if l[j] <= seviye * (1 - DOLUM_ALTI / 100):
            e = min(seviye, o[j])
            stop = e * (1 - stop_p / 100)
            hd = {"+10": e * 1.10, "+15": e * 1.15, "tepe": P, "yari": e + (P - e) / 2}[hedef]
            for t in range(j + 1, son + 1):
                if l[t] <= stop:
                    return (min(stop, o[t]) / e - 1) * 100 - MALIYET, dks[j]
                if h[t] >= hd:
                    return (max(hd, o[t]) / e - 1) * 100 - MALIYET, dks[j]
            return (c[son] / e - 1) * 100 - MALIYET, dks[j]
        P = max(P, h[j])
    return None


def gun_isle(args) -> list[dict]:
    p, onceki = args
    gun = p.stem
    d = pd.read_pickle(p)
    d["dk"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).to_numpy()
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        pc = onceki.get((sym, gun))
        if not pc or np.isnan(pc) or g.high.max() / pc - 1 < 0.30:
            continue
        g = g[g.dk <= KAPANIS]
        if len(g) < 30:
            continue
        dks, o, h, l, c = (g.dk.to_numpy(), g.open.to_numpy(), g.high.to_numpy(), g.low.to_numpy(), g.close.to_numpy())
        v = g.volume.to_numpy().astype(float)
        son = len(c) - 1
        for ad, (G, S, E, IV) in TANIMLAR.items():
            t0 = olay(dks, h, l, c, v, float(pc), G, S, E, IV)
            if t0 is None:
                continue
            dolar30 = float((c[max(0, t0 - 30):t0 + 1] * v[max(0, t0 - 30):t0 + 1]).sum())
            for X, (st, hd) in product(X_LIST, CIKISLAR):
                r = islem(dks, o, h, l, c, t0, X, st, hd, son)
                if r is not None:
                    out.append({"gun": gun, "sym": sym, "tanim": ad, "X": X, "cikis": f"stop{st}/{hd}",
                                "R": r[0], "saat": r[1] / 60, "fiyat": float(c[t0]), "dolar30": dolar30})
    return out


def rapor(t: pd.DataFrame) -> str:
    t = t.assign(ay=t.gun.str[:7], sinav=t.gun >= SINAV,
                 lik=pd.cut(t.dolar30, [-1, 1e6, 1e13], labels=["<1M$", "≥1M$"]))
    kol = ["tanim", "X", "cikis"]

    def tablo(x: pd.DataFrame, k: list[str]) -> pd.DataFrame:
        s = x.groupby(k, observed=True).agg(n=("R", "size"), ort=("R", "mean"), medyan=("R", "median"),
                                            karli=("R", lambda r: (r > 0).mean() * 100))
        s["egitim"] = x[~x.sinav].groupby(k, observed=True)["R"].mean()
        s["sinav"] = x[x.sinav].groupby(k, observed=True)["R"].mean()
        ay = (x.groupby(k + ["ay"], observed=True)["R"].mean() > 0).groupby(k, observed=True).agg(["sum", "size"])
        s["aylar"] = ay["sum"].astype(int).astype(str) + "/" + ay["size"].astype(str)
        return s.round(2)

    s = tablo(t, kol)
    out = [f"Parabolik → derin limit testi — {t.gun.min()} … {t.gun.max()} ({t.gun.nunique()} gün) · NET % (maliyet {MALIYET})",
           f"{len(s)} varyant → en iyiler şansla iyi görünebilir; eğitim VE sınav birlikte artı olmalı.", "",
           "== Hepsi ==", s.to_string(), "",
           "== Likit (son 30 dk ≥ 1M$) — dolum yanılsaması az =="]
    out.append(tablo(t[t.lik == "≥1M$"], kol).to_string())
    out += ["", "== Sığ (< 1M$) =="]
    out.append(tablo(t[t.lik == "<1M$"], kol).to_string())
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    gunluk = pd.read_pickle(VERI / "gunluk.pkl")
    onceki = {(s, str(d)): pc for s, d, pc in zip(gunluk.symbol, gunluk.day, gunluk.prev_close)}
    dosyalar = sorted((VERI / "dk").glob("*.pkl"))
    with ProcessPoolExecutor() as ex:
        satir = [r for parca in ex.map(gun_isle, [(p, onceki) for p in dosyalar], chunksize=4) for r in parca]
    t = pd.DataFrame(satir)
    t.to_pickle(KOK / "sonuc" / "parabolik_v_islem.pkl")
    txt = rapor(t)
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
