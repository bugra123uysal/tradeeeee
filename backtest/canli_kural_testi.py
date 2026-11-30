"""Canlı incelemede (9–27 Kas 2026) kötü görünen grupları 1 yıllık veride sına (30 Kas 2026).

Canlı inceleme (backtest/canli_inceleme.py) şu grupları zararlı gösterdi: gün > %23, RSI sinyal > 70, EMA50'den
> %13 uzak, hacim > 12× son 30 mum, ATR > %3, son 10 mum ort. aralık > %3, BB > %19, ADX > 32, dolum ≤ 4 dk.
Bunlar 14 günlük küçük örnek — 1 yıllık yanlılıksız veride (yuksek_gosterge.pkl, 6888 dolan işlem, NET %, +5/−8,
16:00) hem TÜM dolanlarda hem mevcut GİR seçiminde (gün ≤20 · 11:30+ · kırmızı ≤0,43) tutuyor mu?

Eksik özellikler data_tam dakika mumlarından hesaplanır: rsi_s (sinyal mumunda RSI 14), aralik10 (son 10 mumun
ort. (yüksek−düşük)/kapanış %), fitil_s (sinyal mumu üst fitil / mum boyu).

    py -m backtest.canli_kural_testi   → sonuc/canli_kural_testi.txt
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.yuksek2_ara import EGITIM_ORAN  # noqa: E402
from backtest.yuksek_sonfiltre import rsi  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
TABLO = KOK / "sonuc" / "yuksek_gosterge.pkl"
EK = KOK / "sonuc" / "canli_kural_ek.pkl"
RAPOR = KOK / "sonuc" / "canli_kural_testi.txt"

# ad → (açıklama, maske fonksiyonu: True = ELENECEK grup)
KURALLAR = {
    "gun23": ("gün > %23", lambda t: t.gun > 23),
    "rsi70": ("RSI sinyal > 70", lambda t: t.rsi_s > 70),
    "rsi75": ("RSI sinyal > 75", lambda t: t.rsi_s > 75),
    "e50_13": ("EMA50'den > %13 uzak", lambda t: t.e50_uz > 13),
    "hacim12": ("hacim > 12× son 30 mum", lambda t: t.hacim_kat > 12),
    "atr3": ("ATR > %3", lambda t: t.atr_y > 3),
    "aralik3": ("son 10 mum ort. aralık > %3", lambda t: t.aralik10 > 3),
    "bb19": ("BB genişlik > %19", lambda t: t.bbw > 19),
    "adx32": ("ADX > 32", lambda t: t.adx > 32),
    "dolum4": ("dolum ≤ 4 dk", lambda t: t.dk_dolum <= 4),
    "fitil": ("sinyal mumu üst fitil %14–41", lambda t: t.fitil_s.between(0.143, 0.413)),
}


def gun_isle(arg: tuple[str, pd.DataFrame]) -> list[dict]:
    yol, t = arg
    df = pd.read_pickle(yol)
    gruplar = {s: g for s, g in df.groupby("symbol", sort=False, observed=True)}
    out = []
    for r in t.itertuples():
        g = gruplar.get(r.sym)
        if g is None:
            continue
        dks = g["timestamp"].astype("int64").to_numpy() // 60_000_000
        o, h, l, c = (g[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        i = int(np.searchsorted(dks, r.dk))
        if i >= len(dks) or dks[i] != r.dk or i < 15:
            continue
        boy = h[i] - l[i]
        out.append({"idx": r.Index, "rsi_s": float(rsi(c)[i]),
                    "aralik10": float(((h[i - 9:i + 1] - l[i - 9:i + 1]) / c[i - 9:i + 1]).mean() * 100),
                    "fitil_s": float((h[i] - max(o[i], c[i])) / boy) if boy > 0 else 0.0})
    return out


def tablo() -> pd.DataFrame:
    t = pd.read_pickle(TABLO)
    if EK.exists():
        return t.join(pd.read_pickle(EK))
    isler = [(str(VERI / "dk" / f"{gun}.pkl"), g) for gun, g in t.groupby("gun_tarih")]
    with ProcessPoolExecutor(10) as ex:
        rows = [x for r in ex.map(gun_isle, isler) for x in r]
    ek = pd.DataFrame(rows).set_index("idx")
    ek.to_pickle(EK)
    return t.join(ek)


def ozet(x: pd.DataFrame, kesim) -> str:
    if len(x) < 15:
        return f"n={len(x):>4}  (az)"
    e, s = x[x.gun_tarih < kesim].R, x[x.gun_tarih >= kesim].R
    ay = x.groupby(pd.to_datetime(x.gun_tarih).dt.to_period("M")).R.mean()
    isaret = " ✓" if e.mean() > 0 and s.mean() > 0 else (" ✗" if e.mean() < 0 and s.mean() < 0 else "")
    return (f"n={len(x):>4}  ort {x.R.mean():+6.2f}  eğitim {e.mean():+6.2f}  sınav {s.mean():+6.2f}  "
            f"kârlı %{(x.R > 0).mean() * 100:3.0f}  toplam {x.R.sum():+8.1f}  artı ay {(ay > 0).sum()}/{len(ay)}{isaret}")


def bolum(x: pd.DataFrame, kesim, baslik: str) -> list[str]:
    out = [f"== {baslik} ==", f"  HEPSİ                                {ozet(x, kesim)}", ""]
    for ad, (aciklama, maske) in KURALLAR.items():
        m = maske(x).fillna(False).astype(bool)
        kalan = x[~m]
        out += [f"  {aciklama}",
                f"    elenecek grup                      {ozet(x[m], kesim)}",
                f"    kalan (kural uygulanırsa)          {ozet(kalan, kesim)}",
                f"    → ortalama {x.R.mean():+.2f} → {kalan.R.mean():+.2f} · toplam kâr değişimi {-x[m].R.sum():+.1f}"
                f" · işlem {len(x)} → {len(kalan)}", ""]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t = tablo()
    gunler = sorted(t.gun_tarih.unique())
    kesim = gunler[int(len(gunler) * EGITIM_ORAN)]
    gir = (t.saat >= 11.5) & (t.gun <= 20) & (t.kirmizi_geri <= 0.43)
    txt = "\n".join([
        f"CANLI KURALLARIN 1 YILLIK SINAVI · {gunler[0]} – {gunler[-1]} · NET % (+5/−8, 16:00) · "
        f"eğitim < {kesim} ≤ sınav", "✓ iki dönemde artı · ✗ iki dönemde eksi · 'toplam kâr değişimi' = elenen "
        "grubun toplamının tersi (artı = kural kârı artırır)", "",
        *bolum(t, kesim, "TÜM dolan yüksek işlemleri"),
        *bolum(t[gir], kesim, "MEVCUT GİR (gün ≤20 · 11:30+ · kırmızı ≤0,43)")])
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
