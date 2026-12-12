"""Bir günün "en çok yükselenler" + yükselme-adayları hisselerinde V var mıydı? (12 Ara 2026, kullanıcı isteği)

Kullanıcı 11 Ara'da yükselme adaylarında V gördü. Bu betik o günün listesindeki HER hissede (V yapmayanlar dahil)
1 dk KAPANIŞLARLA bakar (backtest/parabolik_v.py ile aynı ölçü):
  dalga    09:30–15:59 her tepe → kapanışla ≥ %MIN_DUS düşüş → dip. Eski tepe kapanışla geri alınırsa TAM V
           (yeni dalga oradan başlar). Gün sonunda açık kalan dalga: kaybın ≥ yarısı geri → yarım V, yoksa dönmedi.
  parabolik tepeden önceki 30 dk içinde parabolik an (gün ≥ %30, 15 dk ≥ +%20, VWAP + %20) oldu mu
Seçim yanlılığı: liste gün SONU yükselenleri → güçlü kapanan (V tamamlayan) hisseler fazla temsil edilir.

    py -m backtest.gainers_v [YYYY-MM-DD] [SYM1,SYM2 ...]   (tarih yoksa son işlem günü; ek semboller = yükselme adayları)
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sistem.devam_takip import alpaca_mumlar  # noqa: E402
from sistem.liste_yenile import NY  # noqa: E402
from backtest.gainers_test import gainers  # noqa: E402
from backtest.parabolik_v import _onceki  # noqa: E402

RAPOR = Path(__file__).parent / "sonuc" / "gainers_v.txt"
MIN_DUS = 10.0
BAS = 9 * 60 + 30
PAR_G, PAR_S, PAR_E = 30, 20, 20


def _saat(dk: int) -> str:
    return f"{dk // 60:02d}:{dk % 60:02d}"


def v_olc(dks: np.ndarray, h, l, c, v, pc: float) -> dict:
    """Gün içindeki TÜM V'ler: tepe → ≥%MIN_DUS düşüş (kapanış) → dönüş. Son tepeden sonrası da dahil."""
    vw = np.cumsum((h + l + c) / 3 * v) / np.maximum(np.cumsum(v), 1)
    seans = np.flatnonzero((dks >= BAS) & (dks <= 15 * 60 + 59))
    if len(seans) < 30:
        return {}
    a, z = int(seans[0]), int(seans[-1])
    runH = np.maximum.accumulate(h)
    with np.errstate(invalid="ignore", divide="ignore"):
        par = ((runH / pc - 1) * 100 >= PAR_G) & ((c / _onceki(c, 15) - 1) * 100 >= PAR_S) & ((c / vw - 1) * 100 >= PAR_E)
    cs = c[a:z + 1]
    vler = []
    tepe = None                          # şu anki dalganın tepesi (indeks)
    dip = None
    for i in range(len(cs)):
        if tepe is None or (dip is None and cs[i] >= cs[tepe]):
            tepe, dip = i, None
            continue
        if dip is None:
            if cs[i] <= cs[tepe] * (1 - MIN_DUS / 100):
                dip = i
            continue
        if cs[i] < cs[dip]:
            dip = i
        elif cs[i] >= cs[tepe]:          # tam V: eski tepe geri alındı
            vler.append((tepe, dip, i))
            tepe, dip = i, None
    acik = (tepe, dip) if dip is not None else None
    satir = []
    for t, d, son in vler:
        satir.append(f"TAM V {_saat(dks[a + t])}→{_saat(dks[a + d])} −%{(1 - cs[d] / cs[t]) * 100:.0f}→{_saat(dks[a + son])}"
                     + (" [parabolik]" if par[a:a + t + 1][-30:].any() else ""))
    son_durum = ""
    if acik:
        t, d = acik
        geri = (cs[d:].max() - cs[d]) / (cs[t] - cs[d]) * 100
        son_durum = (f"{'yarım V' if geri >= 50 else 'dönmedi'} {_saat(dks[a + t])}→{_saat(dks[a + d])} "
                     f"−%{(1 - cs[d] / cs[t]) * 100:.0f} geri %{geri:.0f}" + (" [parabolik]" if par[a:a + t + 1][-30:].any() else ""))
    par_idx = np.flatnonzero(par[a:z + 1])
    return {"gun_tepe": (cs.max() / pc - 1) * 100, "kapanis_gun": (cs[-1] / pc - 1) * 100,
            "parabolik": _saat(dks[a + par_idx[0]]) if len(par_idx) else "",
            "tam_v": len(vler), "son_dalga": son_durum, "V_listesi": " | ".join(satir)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    ekler = [s for a in sys.argv[1:] if not a[:1].isdigit() for s in a.split(",") if s]
    liste = gainers()
    liste["pc"] = liste.fiyat / (1 + liste.degisim / 100)
    semboller = list(dict.fromkeys(list(liste.sym) + ekler))
    gun_arg = next((a for a in sys.argv[1:] if a[:1].isdigit()), None)
    bars = alpaca_mumlar(semboller, datetime.now(NY) - pd.Timedelta(days=6))
    satirlar = []
    for s in semboller:
        d = pd.DataFrame(bars.get(s, []))
        if d.empty:
            continue
        d["ts"] = pd.to_datetime(d["t"], utc=True).dt.tz_convert(NY)
        d["gun"] = d.ts.dt.strftime("%Y-%m-%d")
        gun = gun_arg or d.gun.max()
        x, once = d[d.gun == gun], d[(d.gun < gun) & (d.ts.dt.hour * 60 + d.ts.dt.minute <= 15 * 60 + 59)]
        if x.empty or once.empty:
            continue
        pc = float(once.c.iloc[-1])
        dks = (x.ts.dt.hour * 60 + x.ts.dt.minute).to_numpy()
        r = v_olc(dks, *(x[k].to_numpy(float) for k in ("h", "l", "c", "v")), pc)
        if r:
            satirlar.append({"sym": s, "aday": s in ekler, "fiyat": float(x.c.iloc[-1]), **r})
    t = pd.DataFrame(satirlar)
    out = [f"{gun} — en çok yükselenler ilk {len(liste)} + yükselme adayları ({', '.join(ekler) or '-'}) · 1 dk KAPANIŞ",
           f"Dalga: tepe → kapanışla ≥%{MIN_DUS:.0f} düşüş. TAM V = eski tepe geri alındı; son_dalga = gün sonunda açık kalan düşüş. parabolik = günün ilk parabolik anı.",
           "", "== Özet =="]
    t["dusus_var"] = (t.tam_v > 0) | (t.son_dalga != "")
    for ad, m in (("parabolik olanlar", t.parabolik != ""), ("parabolik olmayanlar", t.parabolik == "")):
        y = t[m]
        out.append(f"  {ad}: {len(y)} hisse · gün içinde ≥%{MIN_DUS:.0f} düşüş {y.dusus_var.mean() * 100:.0f}% · "
                   f"en az bir TAM V {(y.tam_v > 0).mean() * 100:.0f}% · son dalga yarım V "
                   f"{y.son_dalga.str.startswith('yarım').mean() * 100:.0f}% · son dalga dönmedi {y.son_dalga.str.startswith('dönmedi').mean() * 100:.0f}%")
    tum_v = int(t.tam_v.sum())
    dalga = tum_v + int((t.son_dalga != "").sum())
    out.append(f"  tüm ≥%{MIN_DUS:.0f} düşüş dalgaları: {dalga} · tam V ile biten {tum_v} (%{tum_v / max(dalga, 1) * 100:.0f})")
    out += ["", "== Yükselme adayları =="]
    out.append(t[t.aday].drop(columns=["dusus_var"]).round(1).to_string(index=False) if t.aday.any() else "  (yok)")
    out += ["", "== Tüm liste (gün tepesine göre) =="]
    out.append(t.drop(columns=["dusus_var"]).sort_values("gun_tepe", ascending=False).round(1).to_string(index=False))
    txt = "\n".join(out)
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
