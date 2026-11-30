"""Fiyat üst sınırı 40 $ → 1000 $ olursa ne olur? (8 Kas 2026) — backtest/hafta_tara.py çıktılarından rapor.

  * 40–1000 $ bandı: hafta_2026-10-13_2026-11-06_40-1000usd.pkl (4 hafta, yeni eklenecek hisseler)
  * 0,2–40 $ bandı : hafta_2026-11-02_2026-11-06.pkl (aynı son hafta — birebir karşılaştırma)
Getiriler BRÜT % (maliyet düşülmedi). "site" = yarısı +5 / kalanı +20 / −8 stop; "pine" = +5 / −8.

    py -m backtest.fiyat_karsilastir   → sonuc/fiyat_karsilastir.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).parent / "sonuc"
YENI = KOK / "hafta_2026-10-13_2026-11-06_40-1000usd.pkl"
ESKI = KOK / "hafta_2026-11-02_2026-11-06.pkl"
RAPOR = KOK / "fiyat_karsilastir.txt"


def ozet(t: pd.DataFrame, ad: str) -> list[str]:
    s = t[t.durum == "sinyal"]
    d = s[s.alis.notna()]
    g = d[d.karar == "GİR"]
    a = d[d.karar != "GİR"]
    gun = max(t.gun.nunique(), 1)
    f = lambda x, k: f"{x[k].mean():+.2f}" if len(x) else "—"
    k = lambda x: f"%{(x.pine > 0).mean() * 100:.0f}" if len(x) else "—"
    return [f"{ad:<34} günde: hareketli {len(t) / gun:6.0f} · sinyal {len(s) / gun:5.1f} · dolan {len(d) / gun:4.1f} · "
            f"GİR {len(g) / gun:4.1f}",
            f"{'':<34} GİR ort site {f(g, 'site')} / pine {f(g, 'pine')} (kârlı {k(g)}, n={len(g)}) · "
            f"ALMA-dolan site {f(a, 'site')} / pine {f(a, 'pine')} (n={len(a)})"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    yeni, eski = pd.read_pickle(YENI), pd.read_pickle(ESKI)
    son_hafta = yeni[yeni.gun >= "2026-11-02"]
    out = ["FİYAT ÜST SINIRI 40 $ → 1000 $ — ne eklenir? (BRÜT %, site = yarı-yarı, pine = +5/−8)", "",
           "== AYNI HAFTA (2–6 Kas) ==", *ozet(eski, "0,2–40 $ (şu an)"), *ozet(son_hafta, "40–1000 $ (eklenecek)"),
           *ozet(pd.concat([eski, son_hafta]), "0,2–1000 $ (birlikte)"), "",
           "== 40–1000 $ · 4 HAFTA (13 Eki – 6 Kas) ==", *ozet(yeni, "40–1000 $"), ""]
    d = yeni[(yeni.durum == "sinyal") & yeni.alis.notna()]
    out.append("== 40–1000 $ GÜN GÜN ==")
    for gun, x in yeni.groupby("gun"):
        s = x[x.durum == "sinyal"]
        dg = s[s.alis.notna()]
        g = dg[dg.karar == "GİR"]
        out.append(f"  {gun}  hareketli {len(x):4d} · sinyal {len(s):3d} · dolan {len(dg):3d} · GİR {len(g):2d}"
                   + (f" · GİR ort site {g.site.mean():+.2f} / pine {g.pine.mean():+.2f}" if len(g) else ""))
    out += ["", "== 40–1000 $ GİR LİSTESİ =="]
    for r in d[d.karar == "GİR"].sort_values(["gun", "sinyal"]).itertuples():
        out.append(f"  {r.gun} {r.hisse:<6} sinyal {r.sinyal} gün %{r.sinyal_gun:4.1f} alış {r.alis} "
                   f"→ site {r.site:+5.1f} pine {r.pine:+5.1f} · gün kapanış %{r.gun_kapanis:+.0f}")
    out += ["", "== 40–1000 $ ALMA nedenleri (dolanlar) =="]
    a = d[d.karar != "GİR"].copy()
    a["neden"] = (a.karar.str.replace("ALMA: ", "").str.replace(r"sinyal \d\d:\d\d — .*", "sabah (<11:30)", regex=True)
                  .str.replace(r"sinyalde gün .*", "gün > %20", regex=True)
                  .str.replace(r"sert geri çekilme.*", "sert geri çekilme", regex=True))
    for neden, x in a.groupby("neden"):
        out.append(f"  {neden:<44} n={len(x):4d} · site {x.site.mean():+.2f} · pine {x.pine.mean():+.2f}")
    txt = "\n".join(out)
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
