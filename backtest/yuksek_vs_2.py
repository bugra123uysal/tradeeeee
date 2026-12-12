"""TradingView 'yüksek' (v5) ile 'yüksek 2' (11 Ara) Pine kurallarının 1 yıllık seçimsiz karşılaştırması (13 Ara 2026).

yüksek   : T G M H W V B · gün içi ilk sinyal (premarket dahil) · −%5 limit 30 mum · +%5 / kapanış −%8 · 15:59
yüksek 2 : T G M H W B (hacim yok) · sadece 11:30–15:58 · −%7 limit 30 mum (15:58 iptal) · +%5 / kapanış −%6 · 15:59
GİR      : canlı seçim — yüksek'in ilk sinyali 11:30+ ve gün ≤ %20, −%5, kırmızı ≤ 0,43, +5 / kapanış −8
Limit dolumu için fiyat limitin %0,5 altına inmeli. Maliyet %0,7. Eğitim < 2026-06-11 ≤ sınav.
Ayrıca her sinyal için 'kaçan koşu': sinyal anındaki gün %, gün sonuna kadarki en yüksek % ve önceki dipten tepe.

    py -m backtest.yuksek_vs_2      → sonuc/yuksek_vs_2.{pkl,txt}
"""
from __future__ import annotations

import io
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.yuksek_gelistir import bayraklar  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
SINAV = date(2026, 6, 11)
MALIYET, DOLUM_ALTI, KIRMIZI_MAX = 0.7, 0.5, 0.43

KURAL = {
    "yüksek": dict(bay=["T", "G", "M", "H", "W", "V", "B"], bas=0.0, son=16.0, geri=5, stop=8, gir=False),
    "yüksek 2": dict(bay=["T", "G", "M", "H", "W", "B"], bas=11.5, son=15 + 58 / 60, geri=7, stop=6, gir=False),
    "y2 premarket dahil": dict(bay=["T", "G", "M", "H", "W", "B"], bas=0.0, son=15 + 58 / 60, geri=7, stop=6, gir=False),
    "y2 09:30–11:30": dict(bay=["T", "G", "M", "H", "W", "B"], bas=9.5, son=11.5, geri=7, stop=6, gir=False),
    "y2 sabah gün>20": dict(bay=["T", "M", "H", "W", "B"], bas=4.0, son=11.5, geri=7, stop=6, gir=False, gmin=20),
    "GİR (canlı)": dict(bay=["T", "G", "M", "H", "W", "V", "B"], bas=0.0, son=16.0, geri=5, stop=8, gir=True),
}


def islem(o, h, l, c, saat, s: int, geri: float, stop_y: float, iptal: float) -> dict | None:
    limit = c[s] * (1 - geri / 100)
    son = min(len(c), s + 31)
    for i in range(s + 1, son):
        if saat[i] >= iptal:
            return None
        if l[i] <= limit * (1 - DOLUM_ALTI / 100):
            break
    else:
        return None
    giris = min(limit, o[i])
    ara = slice(s + 1, i)
    kirmizi = float((c[ara] < o[ara]).mean()) if i > s + 1 else None
    hedef, stop = giris * 1.05, giris * (1 - stop_y / 100)
    r = None
    if c[i] < stop:
        r = (c[i] / giris - 1) * 100
    else:
        for j in range(i + 1, len(c)):
            if h[j] >= hedef:
                r = (max(hedef, o[j]) / giris - 1) * 100
                break
            if c[j] < stop or saat[j] >= 15 + 59 / 60:
                r = (c[j] / giris - 1) * 100
                break
        if r is None:
            r = (c[-1] / giris - 1) * 100
    return {"kirmizi": kirmizi, "R": r - MALIYET}


def gun_isle(args) -> list[dict]:
    gun_t, tablo = args
    d = pd.read_pickle(VERI / "dk" / f"{gun_t}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(tablo.index)]
    out = []
    for sym, x in d.groupby("symbol", sort=False):
        ts = x["timestamp"]
        saat = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        x, saat = x[saat < 16.0], saat[saat < 16.0]
        if len(x) < 40:
            continue
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v = x["volume"].to_numpy(float)
        pc = float(tablo.loc[sym, "prev_close"])
        fl, gun = bayraklar(o, h, l, c, v, saat, pc, float(tablo.loc[sym, "adv20"]))
        gun_tepe = (h.max() / pc - 1) * 100
        for ad, k in KURAL.items():
            m = np.logical_and.reduce([fl[b] for b in k["bay"]]) & (saat >= k["bas"]) & (saat < k["son"])
            if "gmin" in k:
                m = m & (gun > k["gmin"])
            if not m.any():
                continue
            s = int(np.argmax(m))
            sonra_tepe = (h[s:].max() / pc - 1) * 100
            satir = {"kural": ad, "gun_tarih": gun_t, "sym": sym, "saat": saat[s], "gun_sinyal": gun[s],
                     "gun_tepe": gun_tepe, "sonra_tepe": sonra_tepe, "dolar": float((c[:s + 1] * v[:s + 1]).sum()),
                     "doldu": False, "R": np.nan}
            if k["gir"] and (saat[s] < 11.5 or gun[s] > 20):
                out.append({**satir, "elendi": "sabah" if saat[s] < 11.5 else "gün>20"})
                continue
            r = islem(o, h, l, c, saat, s, k["geri"], k["stop"], 15 + 58 / 60 if ad.startswith("y") and ad != "yüksek" else 16.0)
            if r is None:
                out.append({**satir, "elendi": "dolmadı"})
                continue
            if k["gir"] and (r["kirmizi"] is None or r["kirmizi"] > KIRMIZI_MAX):
                out.append({**satir, "elendi": "kırmızı"})
                continue
            out.append({**satir, "elendi": "", "doldu": True, "R": r["R"]})
    return out


def ozet(d: pd.DataFrame) -> dict:
    t = d[d.doldu]
    sinav = pd.to_datetime(t.gun_tarih.astype(str)).dt.date >= SINAV
    ay = t.groupby(pd.to_datetime(t.gun_tarih.astype(str)).dt.to_period("M")).R.mean()
    kz, kp = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    return {"sinyal": len(d), "işlem": len(t), "ort": t.R.mean(), "toplam": t.R.sum(), "kazan%": (t.R > 0).mean() * 100,
            "PF": kz / kp if kp else np.nan, "eğitim": t.R[~sinav].mean(), "sınav": t.R[sinav].mean(),
            "artı ay": f"{(ay > 0).sum()}/{len(ay)}"}


def rapor(t: pd.DataFrame) -> str:
    buf = io.StringIO()
    pd.set_option("display.width", 250)
    with redirect_stdout(buf):
        print("yüksek vs yüksek 2 (Pine kuralları birebir) + canlı GİR — 252 gün seçimsiz, maliyet %0,7\n")
        print(pd.DataFrame({k: ozet(t[t.kural == k]) for k in KURAL}).T.round(2).to_string())
        print("\nLikidite (sinyale kadar gün içi dolar hacmi):")
        for k in KURAL:
            d = t[t.kural == k]
            for ad, m in (("<1M$", d.dolar < 1e6), ("1–10M$", d.dolar.between(1e6, 1e7)), ("10M$+", d.dolar > 1e7)):
                z = ozet(d[m])
                print(f"  {k:12s} {ad:7s} işlem {z['işlem']:4d}  ort {z['ort']:+.2f}  eğitim {z['eğitim']:+.2f}  "
                      f"sınav {z['sınav']:+.2f}  artı ay {z['artı ay']}")
        print("\nMaliyet duyarlılığı ve uç işlemler:")
        for k in KURAL:
            d = t[(t.kural == k) & t.doldu].R.sort_values()
            print(f"  {k:20s} %1,0: {(d - 0.3).mean():+.2f}  %1,5: {(d - 0.8).mean():+.2f}  "
                  f"en iyi %2 hariç: {d.iloc[:int(len(d) * 0.98)].mean():+.2f}  medyan {d.median():+.2f}")
        g = t[t.kural == "GİR (canlı)"]
        print("\nGİR elemesi (yüksek'in günün ilk sinyali): ", g.elendi.replace("", "GİR").value_counts().to_dict())
        print("\nBÜYÜK KOŞUCULAR — gün içi tepe ≥ +%100 olan hisse-günler, ilk yüksek sinyali ne zaman/nerede geldi:")
        y = t[t.kural == "yüksek"]
        b = y[y.gun_tepe >= 100]
        print(f"  {len(b)} hisse-gün · sinyal anında gün medyan +%{b.gun_sinyal.median():.0f} · gün tepesi medyan "
              f"+%{b.gun_tepe.median():.0f} · sinyal saati medyan {b.saat.median():.2f}")
        print(f"  sinyal 11:30 öncesi %{(b.saat < 11.5).mean() * 100:.0f} · GİR'e kalan "
              f"{(g[g.gun_tepe >= 100].elendi == '').sum()}")
        # sinyalde alsaydı (sonradan bilinen koşucuya göre seçilmiş — sadece fikir verir)
        print("\nYanılsama kontrolü — 'sinyal geldiği an alsam' kazancı gün tepesine göre değil, TÜM sinyallerde:")
        print(f"  tüm yüksek sinyalleri: sinyalden sonra gün tepesine kalan medyan +%"
              f"{((1 + y.sonra_tepe / 100) / (1 + y.gun_sinyal / 100) * 100 - 100).median():.1f} · "
              f"≥+%30 koşu oranı %{(((1 + y.sonra_tepe / 100) / (1 + y.gun_sinyal / 100)) >= 1.3).mean() * 100:.1f}")
    return buf.getvalue()


def main() -> None:
    g = pd.read_pickle(VERI / "gunluk.pkl").sort_values(["symbol", "day"])
    g["adv20"] = g.groupby("symbol", observed=True)["volume"].transform(lambda s: s.shift(1).rolling(20, 5).mean())
    gd = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = [(date.fromisoformat(p.stem),
              gd[gd["day"] == date.fromisoformat(p.stem)].drop_duplicates("symbol").set_index("symbol")[["prev_close", "adv20"]])
             for p in sorted((VERI / "dk").glob("*.pkl"))]
    out = []
    with ProcessPoolExecutor(10) as ex:
        for n, r in enumerate(ex.map(gun_isle, isler), 1):
            out += r
            if n % 50 == 0:
                print(f"{n}/{len(isler)}", flush=True)
    t = pd.DataFrame(out)
    t.to_pickle(KOK / "sonuc" / "yuksek_vs_2.pkl")
    metin = rapor(t)
    (KOK / "sonuc" / "yuksek_vs_2.txt").write_text(metin, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
