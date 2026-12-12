"""GİR pozisyonu parabolik olunca kâr almak işe yarar mı? (12 Ara 2026, kullanıcı isteği)

backtest/parabolik_v.py: parabolik andan sonra 60 dk içinde ≥%10 düşüş %95. Soru: elimizdeki GİR pozisyonunda
parabolik an gelince kalanı satmak, canlı çıkıştan iyi mi?

GİR: eski yüksek (günün ilk sinyali) · 11:30+ · gün ≤ 20 · 30 mumda −%5 limit (limitin %0,5 altı) · kırmızı ≤ 0,43
     (backtest/yuksek_gerisiz.py önbelleği, 252 gün).
Çıkışlar (maliyet 0,7):
  canlı       sistem/yuksek.py: yüksek ≥ +5 → yarısı satılır; kalan +20'de ya da KAPANIŞ < alış −8'de; 15:59
  canlı+P     aynısı, ama pozisyon açıkken parabolik an gelirse kalanın TAMAMI sonraki mumun açılışında satılır
  hedefsiz    sadece kapanış stopu −8 + 15:59 (koşuyu tamamen tutar) · hedefsiz+P: + parabolikte sat
Parabolik tanımlar (kapanışla, alıştan sonraki mumlarda; 15 dk geriye bakış sinyal mumundan öncesine gidemez):
  P1 gün ≥ 30 · 15 dk ≥ +20 · VWAP + 20   (backtest/parabolik_v.py'deki sıkı tanım)
  P2 gün ≥ 30 · 15 dk ≥ +10 · VWAP + 10
  P3 gün ≥ 20 · 15 dk ≥ +10 · VWAP + 10
  P4           15 dk ≥ +10 · VWAP + 10
  P5           15 dk ≥ +8  · alıştan ≥ +15

    py -m backtest.parabolik_kar
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest import yuksek_gerisiz as YG  # noqa: E402

RAPOR = Path(__file__).parent / "sonuc" / "parabolik_kar.txt"
MALIYET = 0.7
H1, H2, STOP = 5.0, 20.0, 8.0
TANIMLAR = {"P1": (30, 20, 20, None), "P2": (30, 10, 10, None), "P3": (20, 10, 10, None),
            "P4": (None, 10, 10, None), "P5": (None, 8, None, 15)}


def parabolik_mask(k: dict, j: int, e: float, G, S, E, A) -> np.ndarray:
    c, vw = k["c"], k["vwap"]
    pc = c[0] / (1 + k["gun"] / 100)
    n = len(c)
    geri = np.maximum(np.arange(n) - 15, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (c / c[geri] - 1) * 100 >= S
        if G is not None:
            m &= (np.maximum.accumulate(k["h"]) / pc - 1) * 100 >= G
        if E is not None:
            m &= (c / vw - 1) * 100 >= E
        if A is not None:
            m &= (c / e - 1) * 100 >= A
    m[:j + 1] = False                     # alış mumu ve öncesi sayılmaz
    return np.nan_to_num(m, nan=0).astype(bool)


def canli(k: dict, j: int, e: float, par: np.ndarray | None, yari: bool = True) -> tuple[float, bool]:
    """(net getiri %, parabolik satışı oldu mu). yari=False → hedefsiz (sadece kapanış stopu)."""
    o, h, c = k["o"], k["h"], k["c"]
    n = len(c)
    h1, h2, st = e * (1 + H1 / 100), e * (1 + H2 / 100), e * (1 - STOP / 100)
    kalan, gelir = 1.0, 0.0
    for t in range(j, n):
        if t > j and yari and kalan == 1.0 and h[t] >= h1:
            gelir += 0.5 * max(h1, o[t])
            kalan = 0.5
        if t > j and yari and kalan == 0.5 and h[t] >= h2:
            return (gelir + 0.5 * max(h2, o[t])) / e * 100 - 100 - MALIYET, False
        if c[t] < st:
            return (gelir + kalan * c[t]) / e * 100 - 100 - MALIYET, False
        if par is not None and par[t] and t + 1 < n:
            return (gelir + kalan * o[t + 1]) / e * 100 - 100 - MALIYET, True
    return (gelir + kalan * c[-1]) / e * 100 - 100 - MALIYET, False


def tablo(sinyaller: list[dict]) -> pd.DataFrame:
    out = []
    for k in sinyaller:
        g = YG.girisler(k, "GİR (taban)")
        if not g:
            continue
        j, e, _ = g[0]
        rec = {"gun_tarih": str(k["gun_tarih"]), "sym": k["sym"]}
        rec["canlı"], _ = canli(k, j, e, None)
        rec["hedefsiz"], _ = canli(k, j, e, None, yari=False)
        for ad, (G, S, E, A) in TANIMLAR.items():
            m = parabolik_mask(k, j, e, G, S, E, A)
            rec[f"canlı+{ad}"], rec[f"{ad}_oldu"] = canli(k, j, e, m)
            rec[f"hedefsiz+{ad}"], _ = canli(k, j, e, m, yari=False)
            rec[f"{ad}_var"] = bool(m.any())
        out.append(rec)
    return pd.DataFrame(out)


def rapor(t: pd.DataFrame) -> str:
    t = t.assign(ay=t.gun_tarih.str[:7], sinav=t.gun_tarih >= str(YG.SINAV))
    kols = ["canlı", "hedefsiz"] + [f"{b}+{a}" for a in TANIMLAR for b in ("canlı", "hedefsiz")]

    def satir(x: pd.DataFrame, kol: str) -> dict:
        ay = x.groupby("ay")[kol].mean()
        return {"cikis": kol, "n": len(x), "ort": x[kol].mean(), "medyan": x[kol].median(),
                "karli": (x[kol] > 0).mean() * 100, "egitim": x.loc[~x.sinav, kol].mean(),
                "sinav": x.loc[x.sinav, kol].mean(), "aylar": f"{(ay > 0).sum()}/{len(ay)}"}

    out = [f"GİR + parabolikte kâr al — {t.gun_tarih.min()} … {t.gun_tarih.max()} · {len(t)} GİR · NET % (maliyet {MALIYET})",
           "", "== Tüm GİR'ler =="]
    out.append(pd.DataFrame([satir(t, k) for k in kols]).round(2).to_string(index=False))
    out += ["", "== Parabolik satışın GERÇEKTEN olduğu işlemlerde (canlı vs canlı+P, aynı işlemler) =="]
    rows = []
    for a in TANIMLAR:
        x = t[t[f"{a}_oldu"]]
        if not len(x):
            rows.append({"tanim": a, "n": 0})
            continue
        fark = x[f"canlı+{a}"] - x["canlı"]
        rows.append({"tanim": a, "n": len(x), "yılda_%": len(x) / len(t) * 100, "canlı": x["canlı"].mean(),
                     f"canlı+P": x[f"canlı+{a}"].mean(), "fark": fark.mean(), "P_iyi_%": (fark > 0).mean() * 100,
                     "fark_egitim": fark[~x.sinav].mean(), "fark_sinav": fark[x.sinav].mean()})
    out.append(pd.DataFrame(rows).round(2).to_string(index=False))
    out += ["", "== Aynısı hedefsiz çıkış için (hedefsiz vs hedefsiz+P, P'nin olduğu işlemler) =="]
    rows = []
    for a in TANIMLAR:
        x = t[t[f"{a}_var"]]
        if not len(x):
            continue
        fark = x[f"hedefsiz+{a}"] - x["hedefsiz"]
        rows.append({"tanim": a, "n": len(x), "hedefsiz": x["hedefsiz"].mean(), "hedefsiz+P": x[f"hedefsiz+{a}"].mean(),
                     "fark": fark.mean(), "fark_egitim": fark[~x.sinav].mean(), "fark_sinav": fark[x.sinav].mean()})
    out.append(pd.DataFrame(rows).round(2).to_string(index=False))
    return "\n".join(out)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sinyaller = pd.read_pickle(YG.ONBELLEK)
    t = tablo(sinyaller)
    t.to_pickle(Path(__file__).parent / "sonuc" / "parabolik_kar.pkl")
    txt = rapor(t)
    RAPOR.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
