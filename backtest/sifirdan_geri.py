"""Sıfırdan 'sade geri çekilme' sistemi (30 Kas 2026) — Pine göstergeleri olmadan, sadece gün tepesi + VWAP.

sifirdan.py bulgusu: hareketli hisseyi gün içinde PASİF tutmak (12:00–15:30 al, kapanışta sat) her saatte zararda,
ORB da bu evrende zararda. Kâr beklenen tek yer "öğleden sonra geri çekilmede almak". Bu script bunu en sade
haliyle kurar ve mevcut yüksek GİR ile karşılaştırılır:

  * 11:30–15:30 NY arası, bir önceki mumun kapanışında gün değişimi [g_min, g_max] aralığında
  * Limit = (o ana kadarki gün tepesi) × (1 − geri%)  → mum dibi limite değince dolar (açılış altındaysa açılıştan)
  * İsteğe bağlı: dolum anında fiyat VWAP üstünde (bir önceki mumun VWAP'ı)
  * Hisse-gün başına tek işlem · çıkış +%5 hedef / −%8 stop / 15:59 · aynı mumda ikisi → stop (temkinli)
  * Maliyet %0,7 gidiş-dönüş (mevcut testlerle aynı). Eğitim < 2026-06-11 ≤ sınav.

    py -m backtest.sifirdan_geri   → sonuc/sifirdan_geri.pkl
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
CIKTI = KOK / "sonuc" / "sifirdan_geri.pkl"
HEDEF, STOP, MALIYET = 5.0, 8.0, 0.7
BAS, SON = 11.5, 15.5
VARYANT = [  # (ad, geri%, g_min, g_max, vwap_ustu)
    (f"geri{g}_gun{lo}-{hi}{'_vwap' if vw else ''}", g, lo, hi, vw)
    for g in (5, 8) for lo, hi in ((5, 20), (5, 40), (10, 40)) for vw in (False, True)
]


def _cikis(o, h, l, c, i: int, giris: float) -> float:
    hedef, stop = giris * (1 + HEDEF / 100), giris * (1 - STOP / 100)
    if l[i] <= stop:                         # dolum mumunda stop → temkinli
        return -STOP
    for j in range(i + 1, len(c)):
        if l[j] <= stop:
            return (min(stop, o[j]) / giris - 1) * 100
        if h[j] >= hedef:
            return (max(hedef, o[j]) / giris - 1) * 100
    return (c[-1] / giris - 1) * 100


def gun_isle(args) -> list[dict]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        ts = x["timestamp"]
        ts_s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        x, ts_s = x[ts_s < 16.0], ts_s[ts_s < 16.0]
        if len(x) < 60:
            continue
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v, vw = x["volume"].to_numpy(float), x["vwap"].to_numpy(float)
        pc = onceki[sym]
        rth = ts_s >= 9.5
        pv, vv = np.cumsum(np.where(rth, vw * v, 0)), np.cumsum(np.where(rth, v, 0))
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = pv / vv
        tepe = np.maximum.accumulate(h)                       # 04:00'dan beri gün tepesi
        gun_deg = (c / pc - 1) * 100
        aday = np.nonzero((ts_s >= BAS) & (ts_s < SON))[0]
        aday = aday[aday > 0]
        if not len(aday):
            continue
        for ad, geri, lo, hi, vw_sart in VARYANT:
            i_onc = aday - 1
            limit = tepe[i_onc] * (1 - geri / 100)
            ok = (gun_deg[i_onc] >= lo) & (gun_deg[i_onc] <= hi) & (l[aday] <= limit)
            if vw_sart:
                ok &= limit >= vwap[i_onc]
            k = np.nonzero(ok)[0]
            if not len(k):
                continue
            i = aday[k[0]]
            giris = min(limit[k[0]], o[i])
            out.append({"gun_tarih": gun, "sym": sym, "varyant": ad, "saat": ts_s[i], "giris": giris,
                        "gun": gun_deg[i - 1], "dolar_hacim": float(pv[i - 1]),
                        "r": _cikis(o, h, l, c, i, giris)})
    return out


def main() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl")
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = []
    for p in sorted((VERI / "dk").glob("*.pkl")):
        gd = date.fromisoformat(p.stem)
        x = g[g["day"] == gd].drop_duplicates("symbol").set_index("symbol")["prev_close"]
        isler.append((gd, x))
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 50 == 0:
                print(f"{n}/{len(isler)} · {len(out)} işlem", flush=True)
    pd.DataFrame(out).assign(R=lambda t: t["r"] - MALIYET).to_pickle(CIKTI)
    print("bitti", len(out))


if __name__ == "__main__":
    main()


# ── B2: "taze patlama + geri çekilme" — yüksek'in iskeleti, BB/ADX/MACD olmadan (hangi parça iş görüyor?) ──
DOLUM_ALTI = 0.5   # limitin %0,5 altına inmeden dolmuş sayılmaz (yüksek testleriyle aynı: kuyruk önceliği)
PATLAMA = [  # (ad, mom5_min, hacim_kat_min, vwap_ustu, bekleme_mum, geri%, gunun_ilki)
    ("patlama_tam", 2.0, 2.0, True, 30, 5, False),
    ("patlama_hacimsiz", 2.0, 0.0, True, 30, 5, False),
    ("patlama_vwapsiz", 2.0, 2.0, False, 30, 5, False),
    ("patlama_mom1", 1.0, 2.0, True, 30, 5, False),
    ("patlama_geri8", 2.0, 2.0, True, 60, 8, False),
    ("patlama_gunilk", 2.0, 2.0, True, 30, 5, True),
]


def gun_isle_patlama(args) -> list[dict]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        ts = x["timestamp"]
        ts_s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        x, ts_s = x[ts_s < 16.0], ts_s[ts_s < 16.0]
        if len(x) < 60:
            continue
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v, vw = x["volume"].to_numpy(float), x["vwap"].to_numpy(float)
        rth = ts_s >= 9.5
        pv, vv = np.cumsum(np.where(rth, vw * v, 0)), np.cumsum(np.where(rth, v, 0))
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap = pv / vv
            mom5 = np.r_[np.full(5, np.nan), (c[5:] / c[:-5] - 1) * 100]
            ort30 = pd.Series(v).shift(1).rolling(30, min_periods=10).mean().to_numpy()
            hk = v / ort30
        gun_deg = (c / onceki[sym] - 1) * 100
        with np.errstate(invalid="ignore", divide="ignore"):
            vwap_tum = np.cumsum(vw * v) / np.cumsum(v)     # 04:00'dan (TV uzatılmış seans VWAP'ı gibi)
        zaman = (ts_s >= BAS) & (ts_s < SON) & (gun_deg >= 5) & (gun_deg <= 20)
        for ad, m_min, hk_min, vw_sart, bekle, geri, gunun_ilki in PATLAMA:
            ok = (mom5 >= m_min) & (hk >= hk_min) & (gun_deg >= 5)
            if vw_sart:
                ok &= c > (vwap_tum if gunun_ilki else vwap)
            if gunun_ilki:                              # Pine gibi: günün ilk sinyali 11:30 sonrası olmalı
                s = np.nonzero(ok)[0]
                if not len(s) or not zaman[s[0]]:
                    continue
            else:
                s = np.nonzero(ok & zaman)[0]
                if not len(s):
                    continue
            s = s[0]
            limit = c[s] * (1 - geri / 100)
            son = min(len(c), s + 1 + bekle)
            dol = np.nonzero(l[s + 1:son] <= limit * (1 - DOLUM_ALTI / 100))[0]
            if not len(dol):
                continue
            i = s + 1 + dol[0]
            giris = min(limit, o[i])
            kirmizi = float((c[s + 1:i] < o[s + 1:i]).mean()) if i > s + 1 else np.nan
            out.append({"gun_tarih": gun, "sym": sym, "varyant": ad, "saat": ts_s[s], "giris": giris,
                        "gun": gun_deg[s], "dolar_hacim": float(pv[s]), "kirmizi": kirmizi,
                        "r": _cikis(o, h, l, c, i, giris)})
    return out


def main_patlama() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl")
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = [(date.fromisoformat(p.stem),
              g[g["day"] == date.fromisoformat(p.stem)].drop_duplicates("symbol").set_index("symbol")["prev_close"])
             for p in sorted((VERI / "dk").glob("*.pkl"))]
    out = []
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(gun_isle_patlama, isler):
            out += r
    pd.DataFrame(out).assign(R=lambda t: t["r"] - MALIYET).to_pickle(KOK / "sonuc" / "sifirdan_patlama.pkl")
    print("bitti", len(out))
