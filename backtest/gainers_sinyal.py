"""TV 'en çok yükselenler' listesinde yüksek / yüksek 2 sinyali NE ZAMAN geldi, koşunun ne kadarı kaldı (13 Ara 2026).

Her hisse için (Alpaca 1 dk, premarket dahil): gün tepesi %, tepe saati, ilk yüksek sinyali (Pine kuralı, saat/gün
filtresi yok) saati + o andaki gün % + sinyalden sonra kalan en yüksek %, canlı sitenin onu gösterip göstermediği
(11:30+ ve gün ≤ %20), yüksek 2 sinyali (11:30–15:58, hacimsiz). Sinyal fiyatından gün sonu kapanışına getiri de yazılır.

    .venv/Scripts/python.exe -m backtest.gainers_sinyal [YYYY-MM-DD]   → sonuc/gainers_sinyal.txt
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.gainers_test import gainers  # noqa: E402
from backtest.yuksek_gelistir import bayraklar  # noqa: E402
from sistem.devam_takip import NY, alpaca_mumlar  # noqa: E402

RAPOR = Path(__file__).parent / "sonuc" / "gainers_sinyal.txt"
Y1 = ["T", "G", "M", "H", "W", "V", "B"]
Y2 = ["T", "G", "M", "H", "W", "B"]


def _s(x: float) -> str:
    h = int(x)
    return f"{h:02d}:{round((x - h) * 60):02d}"


def ilk(m: np.ndarray) -> int | None:
    return int(np.argmax(m)) if m.any() else None


def hisse(x: pd.DataFrame, pc: float) -> dict:
    saat = (x.ts.dt.hour + x.ts.dt.minute / 60).to_numpy()
    x, saat = x[saat < 16.0], saat[saat < 16.0]
    o, h, l, c, v = (x[k].to_numpy(float) for k in ("o", "h", "l", "c", "v"))
    fl, gun = bayraklar(o, h, l, c, v, saat, pc, 0.0)
    t = int(np.argmax(h))
    r = {"gun_tepe": (h[t] / pc - 1) * 100, "tepe_saat": _s(saat[t]), "kapanis": (c[-1] / pc - 1) * 100,
         "dolar_M": float((c * v).sum()) / 1e6}
    for ad, bay, bas, son in (("y1", Y1, 0.0, 16.0), ("y2", Y2, 11.5, 15 + 58 / 60)):
        i = ilk(np.logical_and.reduce([fl[b] for b in bay]) & (saat >= bas) & (saat < son))
        if i is None:
            r[ad] = "-"
            continue
        kalan = (h[i:].max() / c[i] - 1) * 100
        r[ad] = f"{_s(saat[i])} gün{gun[i]:+.0f}% kalan+{kalan:.0f}% kapanış{(c[-1] / c[i] - 1) * 100:+.0f}%"
        if ad == "y1":
            r["y1_gun"], r["y1_kalan"], r["y1_kap"] = gun[i], kalan, (c[-1] / c[i] - 1) * 100
            r["site"] = "GÖSTERİR" if saat[i] >= 11.5 and gun[i] <= 20 else ("sabah→gizli" if saat[i] < 11.5 else "gün>20→gizli")
    # ham tetiklerin (sadece T + G) ilk anı: en erken "hareket başladı" işareti
    i = ilk(fl["T"] & (gun >= 5))
    r["ilk_tetik"] = f"{_s(saat[i])} gün{gun[i]:+.0f}%" if i is not None else "-"
    return r


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    liste = gainers()
    bars = alpaca_mumlar(list(liste.sym), datetime.now(NY) - pd.Timedelta(days=6))
    gun_arg = next((a for a in sys.argv[1:] if a[:1].isdigit()), None)
    sat = []
    for s in liste.sym:
        d = pd.DataFrame(bars.get(s, []))
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d["t"], utc=True).dt.tz_convert(NY)
        d = d[d.ts.dt.dayofweek < 5]
        d["gun"] = d.ts.dt.strftime("%Y-%m-%d")
        gun = gun_arg or d.gun.max()
        x = d[(d.gun == gun) & (d.ts.dt.hour >= 4)]
        once = d[(d.gun < gun) & (d.ts.dt.hour * 60 + d.ts.dt.minute <= 959)]
        if len(x) < 40 or once.empty:
            continue
        sat.append({"sym": s, **hisse(x.reset_index(drop=True), float(once.c.iloc[-1]))})
    t = pd.DataFrame(sat).sort_values("gun_tepe", ascending=False)
    y = t[t.y1 != "-"]
    out = [f"{gun} en çok yükselenler ({len(t)} hisse) — yüksek sinyali ne zaman geldi?", "",
           f"yüksek sinyali olan {len(y)} · site gösterir {(y.site == 'GÖSTERİR').sum()} · sabah diye gizlenen "
           f"{(y.site == 'sabah→gizli').sum()} · gün>20 diye gizlenen {(y.site == 'gün>20→gizli').sum()}",
           f"sinyal anında gün medyan {y.y1_gun.median():+.0f}% · sinyalden sonra kalan en yüksek medyan +{y.y1_kalan.median():.0f}% · "
           f"sinyalden gün kapanışına medyan {y.y1_kap.median():+.0f}% (artı biten %{(y.y1_kap > 0).mean() * 100:.0f})",
           f"yüksek 2 sinyali olan {(t.y2 != '-').sum()}", ""]
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 60)
    out.append(t[["sym", "gun_tepe", "tepe_saat", "kapanis", "dolar_M", "ilk_tetik", "y1", "site", "y2"]]
               .round(1).to_string(index=False))
    RAPOR.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
