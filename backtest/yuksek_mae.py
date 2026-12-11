"""ekle.txt eleştirisinin test edilmemiş maddeleri (10 Ara 2026).

GİR (limit −5 · 30 mum · kırmızı ≤0,43 · 11:30+ · gün ≤20) üzerinde:
  1) dar stop / ters risk-ödül ızgarası (+6/−4, +8/−4, +10/−5 ...)
  2) MAE / MFE: kazananlar önce ne kadar geri gidiyor, kaybedenler ne kadar lehte gidiyor
  3) likidite: sinyal öncesi 30 dk ortalama dakika dolar hacmi dilimleri
  4) sermaye eğrisi: işlem başı %0,5 / %1 / %2 risk → en büyük düşüş, en uzun zarar serisi
    py -m backtest.yuksek_mae      → sonuc/yuksek_mae.txt
"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest import yuksek_giris as G  # noqa: E402

RAPOR = G.KOK / "sonuc" / "yuksek_mae.txt"
CIKISLAR = [(5, 8), (4, 8), (5, 15), (5, 5), (4, 4), (3, 3), (6, 4), (8, 4), (10, 5), (6, 3), (8, 8)]


def gir_islemleri(kayitlar: list[dict]) -> pd.DataFrame:
    satir = []
    for k in kayitlar:
        g = G.giris(k, "limit", 5, 30)
        if g is None:
            continue
        j, e = g
        kr = G.kirmizi(k, j)
        if kr is None or kr > G.KIRMIZI_MAX:
            continue
        lo, hi = k["l"][j:], k["h"][j:]
        hedef_t = np.nonzero(hi[1:] >= e * 1.05)[0]
        son = j + 1 + hedef_t[0] if len(hedef_t) else len(k["c"]) - 1
        mae = (k["l"][j:son + 1].min() / e - 1) * 100          # hedefe kadar en kötü
        mfe = (hi.max() / e - 1) * 100                           # gün sonuna kadar en iyi
        dolar = k["vort"] * k["sc"]
        rec = {"gun_tarih": k["gun_tarih"], "sym": k["sym"], "saat": k["saat"], "mae": mae, "mfe": mfe,
               "dolar_dk": dolar, "hedef_dk": (son - j) if len(hedef_t) else np.nan}
        for hd, st in CIKISLAR:
            rec[f"+{hd}/−{st}"] = G.cikis(k, j, e, hd, st, False) - G.MALIYET
        satir.append(rec)
    t = pd.DataFrame(satir)
    t["sinav"] = pd.to_datetime(t.gun_tarih).dt.date >= G.SINAV
    t["ay"] = pd.to_datetime(t.gun_tarih).dt.to_period("M")
    return t.sort_values(["gun_tarih", "saat"]).reset_index(drop=True)


def cikis_tablosu(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for hd, st in CIKISLAR:
        c = f"+{hd}/−{st}"
        r = t[c]
        rows.append({"çıkış": c, "ort": r.mean(), "eğitim": r[~t.sinav].mean(), "sınav": r[t.sinav].mean(),
                     "kazan%": (r > 0).mean() * 100, "KF": r[r > 0].sum() / -r[r < 0].sum(),
                     "artı ay": f"{(t.groupby('ay')[c].mean() > 0).sum()}/{t.ay.nunique()}",
                     "en kötü %1": r.quantile(0.01)})
    return pd.DataFrame(rows).round(2)


def sermaye(r: pd.Series, risk: float, stop: float = 8.0) -> dict:
    """Pozisyon = risk/stop; işlemler sırayla (çakışma yok sayılır). r: net % getiri."""
    katsayi = risk / stop
    eq = np.cumprod(1 + r.to_numpy() * katsayi / 100)
    tepe = np.maximum.accumulate(eq)
    dd = (eq / tepe - 1).min() * 100
    seri = en = 0
    for x in r:
        seri = seri + 1 if x < 0 else 0
        en = max(en, seri)
    return {"risk %": risk, "pozisyon % hesap": round(katsayi * 100, 1), "yıl sonu %": round((eq[-1] - 1) * 100, 1),
            "en büyük düşüş %": round(dd, 1), "en uzun zarar serisi": en}


def main() -> None:
    kayitlar = pd.read_pickle(G.ONBELLEK)
    t = gir_islemleri(kayitlar)
    t.to_pickle(G.KOK / "sonuc" / "yuksek_mae.pkl")
    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 200)
        print(f"GİR işlemleri: {len(t)}  (maliyet %{G.MALIYET} düşülmüş)\n")
        print("1) ÇIKIŞ IZGARASI (ters risk/ödül dahil)")
        print(cikis_tablosu(t).to_string(index=False))
        k = t["+5/−8"] > 0
        print("\n2) MAE / MFE  (MAE: girişten +5 hedefe kadar en derin düşüş)")
        print(f"  kazananlar (n={k.sum()}): MAE dilimleri")
        print(pd.cut(t.mae[k], [-100, -8, -6, -4, -3, -2, -1, 0.01]).value_counts().sort_index().to_string())
        print(f"  kazananların hedefe varma süresi (dk) medyan {t.hedef_dk[k].median():.0f}, %75 {t.hedef_dk[k].quantile(.75):.0f}")
        print(f"  kaybedenler (n={(~k).sum()}): MFE (gün içi en iyi) dilimleri")
        print(pd.cut(t.mfe[~k], [-100, 0, 1, 2, 3, 4, 5, 100]).value_counts().sort_index().to_string())
        print("\n3) LİKİDİTE — sinyal öncesi 30 dk ortalama dakika dolar hacmi")
        t["likidite"] = pd.qcut(t.dolar_dk, 4, labels=["en düşük", "düşük", "yüksek", "en yüksek"])
        lt = t.groupby("likidite", observed=True).agg(
            n=("+5/−8", "size"), dolar_dk_medyan=("dolar_dk", "median"), ort=("+5/−8", "mean"),
            eğitim=("+5/−8", lambda x: x[~t.loc[x.index, "sinav"]].mean()),
            sınav=("+5/−8", lambda x: x[t.loc[x.index, "sinav"]].mean()),
            en_kotu_1=("+5/−8", lambda x: x.quantile(0.01)))
        print(lt.round(2).to_string())
        print("\n4) SERMAYE (+5/−8, işlemler tarih sırasıyla, bileşik, çakışma yok sayıldı)")
        print(pd.DataFrame([sermaye(t["+5/−8"], r) for r in (0.5, 1.0, 2.0)]).to_string(index=False))
    RAPOR.write_text(buf.getvalue(), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
