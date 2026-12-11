"""EARLY radar puanı (sistem/radar.py) işe yarıyor mu? 1 yıl, data_tam (11 Ara 2026).

Her hisse-gün için 09:45–15:30 arası her 5. mum bir "radar anı"dır (sinyal gelmeden önceki anlar; gün aralığı
şartı sağlananlar = radarın listeleyeceği hisseler). Etiketler:
  sinyal30 : sonraki 30 mumda günün ilk 'yüksek' sinyali geliyor mu
  gir30    : ... ve o sinyal GİR oluyor mu (11:30+, gün ≤ 20, −%5 sakin dolum)
  ileri30  : sonraki 30 mumda en yüksek fiyat / şimdiki kapanış (%) ve 30 mum sonraki kapanış (%)
Kapsama: GİR olan sinyallerin kaçında, sinyalden 5–30 dk önce radar puanı ≥ k idi; ilk kez ≥ k olduğu an ile
sinyal arası (öncü süre). Dikkat: data_tam sadece gün içinde +%5'e değen hisseleri içerir (seçim yanlılığı yok
sayılabilir çünkü radar da sadece gün ≥ %5 hisseleri listeler).

    py -m backtest.radar_test   → sonuc/radar_test.txt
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
from sistem import radar as R  # noqa: E402
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402
from backtest import yuksek_coklu as YC  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
RAPOR = KOK / "sonuc" / "radar_test.txt"
ADIM, ILERI = 5, 30


def _hisse(x: pd.DataFrame, pc: float) -> tuple[list[dict], dict | None]:
    ts = x["timestamp"]
    s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    x, s = x[s < 16.0], s[s < 16.0]
    if len(x) < 60:
        return [], None
    dks = x["timestamp"].astype("int64").to_numpy() // 60_000_000
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    g = S.gostergeler(o, h, l, c, v)
    Y.GUNLUK_MAX = 1
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, g, pc, int(dks[0]))
    sig = idx[0] if idx else None
    gir, r_gir = False, None
    if sig is not None and s[sig] >= 11.5 and (c[sig] / pc - 1) * 100 <= 20:
        r = YC._islem(o, h, l, c, s, sig)
        if r is not None and r["kirmizi"] is not None and r["kirmizi"] <= 0.43:
            gir, r_gir = True, r["r"] - 0.7
    f = R.sartlar_dizi(dks, o, h, l, c, v, g, pc, int(dks[0]))
    puan = np.sum([f[k] for k in f], axis=0)
    son = sig if sig is not None else len(c)
    anlar = []
    for i in range(0, son, ADIM):
        if not (9.75 <= s[i] < 15.5) or not f["gun"][i] or i + 1 >= len(c):
            continue
        j = min(len(c), i + 1 + ILERI)
        anlar.append({"puan": int(puan[i]), "sinyal30": sig is not None and sig - i <= ILERI,
                      "gir30": gir and sig - i <= ILERI, "tepe30": (h[i + 1:j].max() / c[i] - 1) * 100,
                      "kap30": (c[j - 1] / c[i] - 1) * 100, "eksik_mom": not f["mom"][i]})
    ozet = None
    if gir:
        once = {}
        for k in range(4, 8):
            ilk = next((i for i in range(max(0, sig - 120), sig - 4) if puan[i] >= k and f["gun"][i]), None)
            once[f"oncu{k}"] = sig - ilk if ilk is not None else None
        ozet = {"R": r_gir, **once}
    return anlar, ozet


def gun_isle(args) -> tuple[pd.DataFrame, list[dict]]:
    gun, onceki = args
    d = pd.read_pickle(VERI / "dk" / f"{gun}.pkl")
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(onceki.index)]
    anlar, girler = [], []
    for sym, x in d.groupby("symbol", sort=False):
        a, oz = _hisse(x.sort_values("timestamp"), float(onceki[sym]))
        anlar += a
        if oz:
            girler.append(oz | {"gun_tarih": gun, "sym": sym})
    if not anlar:
        return pd.DataFrame(), girler
    t = pd.DataFrame(anlar)
    ag = t.groupby("puan").agg(n=("puan", "size"), sinyal30=("sinyal30", "sum"), gir30=("gir30", "sum"),
                               tepe30=("tepe30", "sum"), kap30=("kap30", "sum"),
                               tepe5=("tepe30", lambda z: (z >= 5).sum())).reset_index()
    ag["hisse_gun"] = len(t)
    return ag.assign(gun_tarih=gun), girler


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    g = pd.read_pickle(VERI / "gunluk.pkl")
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(0.20, 40.0)]
    isler = [(date.fromisoformat(p.stem),
              g[g["day"] == date.fromisoformat(p.stem)].drop_duplicates("symbol").set_index("symbol")["prev_close"])
             for p in sorted((VERI / "dk").glob("*.pkl"))]
    parcalar, girler = [], []
    with ProcessPoolExecutor(10) as ex:
        for n, (a, gl) in enumerate(ex.map(gun_isle, isler), 1):
            parcalar.append(a)
            girler += gl
            if n % 50 == 0:
                print(f"{n}/{len(isler)}", flush=True)
    t = pd.concat(parcalar).groupby("puan")[["n", "sinyal30", "gir30", "tepe30", "kap30", "tepe5"]].sum()
    gun_sayi = len(isler)
    gr = pd.DataFrame(girler)
    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 200)
        print(f"{gun_sayi} gün · radar anı = 09:45–15:30 her 5 dk, gün %5–20, sinyalden önce.\n")
        r = pd.DataFrame({"an": t.n, "günde an": t.n / gun_sayi,
                          "sinyal30 %": t.sinyal30 / t.n * 100, "GİR30 %": t.gir30 / t.n * 100,
                          "30dk tepe ort %": t.tepe30 / t.n, "30dk sonra kapanış ort %": t.kap30 / t.n,
                          "30dk içinde +%5 %": t.tepe5 / t.n * 100})
        taban = t.sinyal30.sum() / t.n.sum() * 100
        r["lift"] = r["sinyal30 %"] / taban
        print("── Puana göre (7 = tüm şartlar)")
        print(r.round(2).to_string(), "\n")
        k = t.sort_index(ascending=False).cumsum()
        print("── Puan ≥ k listesi (radar eşiği seçimi)")
        print(pd.DataFrame({"günde an": k.n / gun_sayi, "sinyal30 %": k.sinyal30 / k.n * 100,
                            "GİR30 %": k.gir30 / k.n * 100,
                            "yakalanan sinyal payı %": k.sinyal30 / t.sinyal30.sum() * 100}).round(2).to_string(), "\n")
        print(f"── GİR olan sinyaller: {len(gr)} (ort R {gr.R.mean():+.2f}). Sinyalden ≥5 dk önce radarda görünme")
        for kk in range(4, 8):
            col = gr[f"oncu{kk}"]
            print(f"  puan ≥ {kk}: %{col.notna().mean() * 100:.0f} önceden göründü · medyan öncü {col.median():.0f} dk"
                  f" · göründüyse R {gr.R[col.notna()].mean():+.2f} / görünmediyse {gr.R[col.isna()].mean():+.2f}")
    yazi = buf.getvalue()
    RAPOR.write_text(yazi, encoding="utf-8")
    print(yazi)


if __name__ == "__main__":
    main()
