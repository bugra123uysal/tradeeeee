"""Pine "günde 1 sinyal" kuralının maliyeti (30 Kas 2026) — canlı kodun kendi fonksiyonuyla (sistem/yuksek.py).

Canlı takipçi hisse başına günün İLK yüksek sinyaline bakar; o sinyal 11:30'dan önceyse ALMA olur ve hisse o gün
bir daha değerlendirilmez. Burada iki seçim aynı veride karşılaştırılır:
  mevcut : günün ilk sinyali · 11:30 sonrası ve gün ≤ %20 ise aday
  coklu  : 11:30 sonrası gün ≤ %20 olan İLK sinyal (sabahki sinyal hakkı yemez)
Sonra ikisinde de mevcut GİR seçimi: 30 mum içinde −%5 (limitin %0,5 altı) dolum · kırmızı ≤ 0,43 · +5/−8/15:59 ·
maliyet %0,7. Eğitim < 2026-06-11 ≤ sınav.

    py -m backtest.yuksek_coklu   → sonuc/yuksek_coklu.pkl
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
CIKTI = KOK / "sonuc" / "yuksek_coklu.pkl"
GERI, PENCERE, DOLUM_ALTI, HEDEF, STOP, MALIYET = 5.0, 30, 0.5, 5.0, 8.0, 0.7
SAAT_MIN, GUN_MAX, KIRMIZI_MAX = 11.5, 20.0, 0.43


def _cikis(o, h, l, c, i: int, giris: float) -> float:
    hedef, stop = giris * (1 + HEDEF / 100), giris * (1 - STOP / 100)
    if l[i] <= stop:
        return -STOP
    for j in range(i + 1, len(c)):
        if l[j] <= stop:
            return (min(stop, o[j]) / giris - 1) * 100
        if h[j] >= hedef:
            return (max(hedef, o[j]) / giris - 1) * 100
    return (c[-1] / giris - 1) * 100


def _islem(o, h, l, c, ts_s, s: int) -> dict | None:
    limit = c[s] * (1 - GERI / 100)
    son = min(len(c), s + 1 + PENCERE)
    dol = np.nonzero(l[s + 1:son] <= limit * (1 - DOLUM_ALTI / 100))[0]
    if not len(dol):
        return None
    i = s + 1 + dol[0]
    ara = slice(s + 1, i)
    kirmizi = float((c[ara] < o[ara]).mean()) if i > s + 1 else None
    giris = min(limit, o[i])
    return {"saat": ts_s[s], "giris": giris, "kirmizi": kirmizi, "r": _cikis(o, h, l, c, i, giris)}


def gun_isle(args) -> list[dict]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    Y.GUNLUK_MAX = 10_000
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        ts = x["timestamp"]
        ts_s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        x, ts_s = x[ts_s < 16.0], ts_s[ts_s < 16.0]
        if len(x) < 40:
            continue
        dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000_000
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v = x["volume"].to_numpy(float)
        pc = float(onceki[sym])
        idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, S.gostergeler(o, h, l, c, v), pc, int(dks[0]))
        if not idx:
            continue
        uygun = [i for i in idx if ts_s[i] >= SAAT_MIN and (c[i] / pc - 1) * 100 <= GUN_MAX]
        secim = {"mevcut": idx[0] if idx[0] in uygun else None, "coklu": uygun[0] if uygun else None}
        for ad, s in secim.items():
            if s is None:
                continue
            r = _islem(o, h, l, c, ts_s, s)
            if r is not None:
                out.append({"gun_tarih": gun, "sym": sym, "secim": ad, "sabah_sinyal": ts_s[idx[0]] < SAAT_MIN,
                            "gun": (c[s] / pc - 1) * 100, "dolar_hacim": float((c[:s + 1] * v[:s + 1]).sum()), **r})
    return out


def main() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl")
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = [(date.fromisoformat(p.stem),
              g[g["day"] == date.fromisoformat(p.stem)].drop_duplicates("symbol").set_index("symbol")["prev_close"])
             for p in sorted((VERI / "dk").glob("*.pkl"))]
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 50 == 0:
                print(f"{n}/{len(isler)} · {len(out)}", flush=True)
    t = pd.DataFrame(out).assign(R=lambda t: t["r"] - MALIYET)
    t["gir"] = t["kirmizi"].notna() & (t["kirmizi"] <= KIRMIZI_MAX)
    t.to_pickle(CIKTI)
    print("bitti", len(t))


if __name__ == "__main__":
    main()
