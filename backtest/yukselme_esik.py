"""'yükselme-adayları' tarayıcısında premarket değişim eşiği: %10 yerine %6–7 olsa ne değişir? (11 Ara 2026)

Aday (data_tam, 1 yıl): premarket son fiyatı önceki kapanışa göre > eşik · premarket hacmi > 100 bin ·
float ≤ 20 M (float.pkl, bugünkü float — yaklaşık) · önceki kapanış ≥ 1 $.
Her aday için (NET %, maliyet 0,7 düşülmüş):
  * kirilim  : DEVAM ADAYI kuralı (haber hariç — geçmiş haber verisi yok): 09:35 sonrası 1 dk kapanış premarket
               tepesini geçer + hacim ≥ 2× önceki 5 mum → sonraki mum açılışında al; +10/−8 (1 dk kapanış) / 16:00
  * acilis   : 09:30 açılışta al → 16:00 sat
  * gir      : aynı hisse aynı gün 'yüksek' GİR (taban) işlemi, +5/−8 (backtest/yuksek_gerisiz önbelleğinden)

    py -m backtest.yukselme_esik
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest import yuksek_gerisiz as YG  # noqa: E402

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
RAPOR = KOK / "sonuc" / "yukselme_esik.txt"
SINAV = "2026-06-11"
ALT_ESIK, PM_HACIM, MAX_FLOAT, MIN_FIYAT = 5.0, 100_000, 20e6, 1.0
HEDEF, STOP, HACIM_KAT, HACIM_ONCEKI, MALIYET = 10.0, 8.0, 2.0, 5, 0.7
BANTLAR = [(6, 7), (7, 8), (8, 10), (10, 15), (15, 25), (25, 1e9)]
ESIKLER = [5, 6, 7, 8, 10, 15]


def kirilim(dks, o, h, c, v, pm_tepe: float) -> float:
    seans = np.flatnonzero((dks >= 9 * 60 + 35) & (dks < 16 * 60))
    for k in seans[c[seans] > pm_tepe]:
        onceki = v[max(0, k - HACIM_ONCEKI):k]
        if not len(onceki) or onceki.mean() <= 0 or v[k] < HACIM_KAT * onceki.mean():
            continue
        son = seans[-1]
        if k + 1 > son:
            return np.nan
        giris = o[k + 1]
        cc, hh = c[k + 1:son + 1], h[k + 1:son + 1]
        st = np.flatnonzero(cc < giris * (1 - STOP / 100))
        hd = np.flatnonzero(hh >= giris * (1 + HEDEF / 100))
        k_st = st[0] if len(st) else len(cc)
        k_hd = hd[0] if len(hd) else len(cc)
        if k_hd < len(cc) and k_hd <= k_st:
            return HEDEF - MALIYET
        return (cc[min(k_st, len(cc) - 1)] / giris - 1) * 100 - MALIYET
    return np.nan


def gun_isle(args) -> list[dict]:
    p, onceki, flt = args
    gun = p.stem
    d = pd.read_pickle(p)
    d["dk"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).to_numpy()
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        pc = onceki.get((sym, gun))
        if pc is None or not pc or np.isnan(pc) or pc < MIN_FIYAT:
            continue
        pm = g[g.dk < 570]
        if pm.empty or pm.volume.sum() <= PM_HACIM:
            continue
        pm_deg = (pm.close.iloc[-1] / pc - 1) * 100
        if pm_deg <= ALT_ESIK:
            continue
        s = g[(g.dk >= 570) & (g.dk < 960)]
        if s.empty:
            continue
        dks, o, h, c, v = (g.dk.to_numpy(), g.open.to_numpy(), g.high.to_numpy(), g.close.to_numpy(),
                           g.volume.to_numpy().astype(float))
        out.append({"gun": gun, "sym": sym, "pm_deg": pm_deg, "float_ok": flt.get(sym, np.inf) <= MAX_FLOAT,
                    "acilis": (s.close.iloc[-1] / s.open.iloc[0] - 1) * 100 - MALIYET,
                    "kirilim": kirilim(dks, o, h, c, v, pm.high.max())})
    return out


def gir_tablosu() -> pd.DataFrame:
    sinyaller = pd.read_pickle(YG.ONBELLEK)
    rows = []
    for k in sinyaller:
        for j, e, _ in YG.girisler(k, "GİR (taban)"):
            rows.append({"gun": str(k["gun_tarih"]), "sym": k["sym"], "gir": YG.cikis(k, j, e, 5, 8) - YG.MALIYET})
    return pd.DataFrame(rows).groupby(["gun", "sym"], as_index=False)["gir"].mean()


def _satir(ad: str, x: pd.DataFrame, gun_sayi: int) -> str:
    def f(s: pd.Series) -> str:
        s = s.dropna()
        return f"{len(s):>5} {s.mean():+6.2f} %{(s > 0).mean() * 100:3.0f}" if len(s) else f"{0:>5}     —     "
    return (f"  {ad:<14} aday {len(x):>5} (günde {len(x) / gun_sayi:4.1f}) │ kırılım {f(x.kirilim)} │ "
            f"açılış {f(x.acilis)} │ GİR {f(x.gir)}")


def rapor(df: pd.DataFrame) -> str:
    gun_sayi = df.gun.nunique()
    out = [f"yükselme-adayları premarket eşiği — {df.gun.min()} … {df.gun.max()} ({gun_sayi} gün)",
           "NET % (maliyet 0,7). Sütunlar: işlem sayısı · ortalama · kârlı oranı.",
           "kırılım = DEVAM ADAYI kuralı (haber şartı hariç) +10/−8 · açılış = 09:30 al 16:00 sat · "
           "GİR = aynı gün 'yüksek' GİR +5/−8", ""]
    for baslik, m in (("FLOAT ≤ 20 M (şu anki tarayıcı)", df.float_ok), ("FLOAT FİLTRESİZ", df.index == df.index)):
        d = df[m]
        for donem, dm in (("TÜM YIL", d.index == d.index), ("EĞİTİM", d.gun < SINAV), ("SINAV", d.gun >= SINAV)):
            x = d[dm]
            gs = max(1, x.gun.nunique())
            out.append(f"== {baslik} · {donem} — eşik (premarket değişim >) ==")
            out += [_satir(f"> %{e}", x[x.pm_deg > e], gs) for e in ESIKLER]
            out.append("   bantlar:")
            out += [_satir(f"%{a:g}–{b:g}" if b < 1e8 else f"%{a:g}+", x[(x.pm_deg > a) & (x.pm_deg <= b)], gs)
                    for a, b in BANTLAR]
            out.append("")
    return "\n".join(out)


def main() -> None:
    gunluk = pd.read_pickle(VERI / "gunluk.pkl")
    onceki = {(s, str(d)): pc for s, d, pc in zip(gunluk.symbol, gunluk.day, gunluk.prev_close)}
    flt = pd.read_pickle(VERI / "float.pkl")
    dosyalar = sorted((VERI / "dk").glob("*.pkl"))
    with ProcessPoolExecutor() as ex:
        satir = [r for parca in ex.map(gun_isle, [(p, onceki, flt) for p in dosyalar], chunksize=4) for r in parca]
    df = pd.DataFrame(satir).merge(gir_tablosu(), on=["gun", "sym"], how="left")
    df.to_csv(KOK / "sonuc" / "yukselme_esik.csv", index=False)
    txt = rapor(df)
    RAPOR.write_text(txt, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
