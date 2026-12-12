"""V dönüşü: günü büyük artıda olan hisse tepeden sert düşer, sonra geri döner — nasıl yakalanır? (12 Ara 2026)

Kullanıcının 11 Ara grafikleri (GVH, XTLB, YSXT, GNLN): gün +%30…+%200, tepeden −%15…−%25 düşüş, sonra tepeye dönüş.
Seçilmiş örnekler kazananlar → burada 1 yılın TÜM benzer düşüşleri (dönmeyenler dahil) test edilir.

Olay: 09:35–15:00 arasında, günün tepesi (04:00'dan beri) önceki kapanışa göre ≥ G iken fiyat tepeden ≥ D düşer.
Girişler (olaydan sonra ilk tetik, en geç 15:00; sinyal mumunun KAPANIŞINDAN sonraki mumun AÇILIŞINDA alınır):
  dipte     : düşüş seviyesinde limit (H×(1−D)) — bıçak yakalama
  dön+R     : dipten (olaydan beri en düşük) +R% kapanış
  vwap      : düşüşte VWAP altına inmiş fiyat tekrar VWAP üstünde kapanır
  kırılım10 : dip en az 5 mum önce; kapanış son 10 mumun tepesinin üstünde (yükselen dip onayı)
Çıkışlar: stop −8 (sabit) veya V dibi; hedef eski tepe (V tamamlanır) veya +10; 15:59 kapanış. Maliyet 0,7.

    py -m backtest.v_donus
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
RAPOR = KOK / "sonuc" / "v_donus.txt"
SINAV = "2026-06-11"
MALIYET = 0.7
DOLUM_ALTI = 0.5        # limit dolumu: fiyat seviyenin %0,5 ALTINA inmeli (değmek yetmez — GİR testiyle aynı)
BAS, SON_GIRIS, KAPANIS = 9 * 60 + 35, 15 * 60, 15 * 60 + 59
G_LIST = [20, 30, 50]
D_LIST = [10, 15, 20, 25]
GIRISLER = ["dipte", "dön+5", "dön+10", "vwap", "kırılım10"]
CIKISLAR = [("stop8", "tepe"), ("stop8", "+10"), ("dip", "tepe"), ("dip", "+10")]


def _cikis(o, h, l, c, j: int, giris: float, stop: float, hedef: float, son: int) -> float:
    """j. mumun açılışında (dipte: j. mum içinde) alındı. Sonraki mumlarda stop önce (temkinli)."""
    for t in range(j, son + 1):
        if l[t] <= stop:
            return (min(stop, o[t]) / giris - 1) * 100 if t > j else (stop / giris - 1) * 100
        if h[t] >= hedef and t > j:
            return (max(hedef, o[t]) / giris - 1) * 100
    return (c[son] / giris - 1) * 100


def _giris(kural: str, t0: int, H: float, D: float, o, h, l, c, vw, dks) -> tuple[int, float, float] | None:
    """(alış mumu, alış fiyatı, V dibi) — yoksa None."""
    seviye = H * (1 - D / 100)
    if kural == "dipte":
        return t0, min(seviye, o[t0]), l[t0]
    dip, dip_t, vwap_alti = l[t0], t0, c[t0] < vw[t0]
    for k in range(t0 + 1, len(c) - 1):
        if dks[k] > SON_GIRIS:
            return None
        if l[k] < dip:
            dip, dip_t = l[k], k
        vwap_alti = vwap_alti or c[k] < vw[k]
        if kural.startswith("dön+"):
            ok = c[k] >= dip * (1 + float(kural[4:]) / 100)
        elif kural == "vwap":
            ok = vwap_alti and c[k] > vw[k] and c[k - 1] <= vw[k - 1]
        elif kural == "kırılım10":
            ok = k >= 10 and k - dip_t >= 5 and c[k] > h[k - 10:k].max()
        else:
            raise ValueError(kural)
        if ok:
            return k + 1, o[k + 1], dip
    return None


def hisse_gun(dks, o, h, l, c, v, pc: float, gun: str, sym: str) -> list[dict]:
    tp = (h + l + c) / 3
    vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
    runH = np.maximum.accumulate(h)
    son = int(np.searchsorted(dks, KAPANIS, side="right")) - 1
    out = []
    for G, D in product(G_LIST, D_LIST):
        ok = (dks >= BAS) & (dks <= SON_GIRIS) & (runH / pc - 1 >= G / 100) & (l <= runH * (1 - D / 100) * (1 - DOLUM_ALTI / 100))
        idx = np.flatnonzero(ok)
        if not len(idx):
            continue
        t0 = int(idx[0])
        H = float(runH[t0])
        for kural in GIRISLER:
            g = _giris(kural, t0, H, D, o, h, l, c, vw, dks)
            if g is None or g[0] > son:
                continue
            j, e, dip = g
            for st, hd in CIKISLAR:
                stop = e * 0.92 if st == "stop8" else min(dip * 0.995, e * 0.99)
                hedef = H if hd == "tepe" else e * 1.10
                if hedef <= e:
                    continue
                r = _cikis(o, h, l, c, j, e, stop, hedef, son) - MALIYET
                out.append({"gun": gun, "sym": sym, "G": G, "D": D, "giris": kural, "cikis": f"{st}/{hd}",
                            "saat": dks[j] / 60, "gun_deg": (H / pc - 1) * 100, "fiyat": e,
                            "dolar30": float((c[max(0, j - 30):j] * v[max(0, j - 30):j]).sum()), "R": r})
    return out


def gun_isle(args) -> list[dict]:
    p, onceki = args
    gun = p.stem
    d = pd.read_pickle(p)
    d["dk"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).to_numpy()
    out = []
    for sym, g in d.groupby("symbol", sort=False):
        pc = onceki.get((sym, gun))
        if not pc or np.isnan(pc) or g.high.max() / pc - 1 < min(G_LIST) / 100:
            continue
        g = g[g.dk <= KAPANIS]
        if len(g) < 30:
            continue
        out += hisse_gun(g.dk.to_numpy(), g.open.to_numpy(), g.high.to_numpy(), g.low.to_numpy(),
                         g.close.to_numpy(), g.volume.to_numpy().astype(float), float(pc), gun, sym)
    return out


def rapor(t: pd.DataFrame) -> str:
    t = t.assign(ay=t.gun.str[:7], sinav=t.gun >= SINAV)
    grp = t.groupby(["G", "D", "giris", "cikis"])
    s = grp.agg(n=("R", "size"), ort=("R", "mean"), karli=("R", lambda x: (x > 0).mean() * 100),
                medyan=("R", "median")).reset_index()
    eg = t[~t.sinav].groupby(["G", "D", "giris", "cikis"])["R"].mean().rename("egitim")
    sn = t[t.sinav].groupby(["G", "D", "giris", "cikis"])["R"].mean().rename("sinav")
    ay = (t.groupby(["G", "D", "giris", "cikis", "ay"])["R"].mean() > 0).groupby(["G", "D", "giris", "cikis"]).agg(
        ["sum", "size"])
    s = s.merge(eg, on=["G", "D", "giris", "cikis"]).merge(sn, on=["G", "D", "giris", "cikis"])
    s = s.merge(ay.reset_index(), on=["G", "D", "giris", "cikis"])
    s["aylar"] = s["sum"].astype(int).astype(str) + "/" + s["size"].astype(str)
    gun_sayi = t.gun.nunique()
    s["gunde"] = s.n / gun_sayi
    kol = ["G", "D", "giris", "cikis", "n", "gunde", "ort", "medyan", "karli", "egitim", "sinav", "aylar"]
    fmt = s[kol].round(2)
    out = [f"V dönüşü testi — {t.gun.min()} … {t.gun.max()} ({gun_sayi} gün) · NET % (maliyet {MALIYET})",
           f"Toplam {len(fmt)} varyant denendi → en iyiler şansla iyi görünebilir; eğitim VE sınav birlikte artı olmalı.",
           "", "== Giriş türüne göre ortalama (tüm G/D/çıkış birlikte) =="]
    out.append(t.groupby("giris")["R"].agg(["size", "mean", "median"]).round(2).to_string())
    out += ["", "== Gün artışı (G) ve düşüş (D) — 'dön+5', stop8/tepe =="]
    x = s[(s.giris == "dön+5") & (s.cikis == "stop8/tepe")]
    out.append(x[kol].round(2).to_string(index=False))
    out += ["", "== Eğitim ve sınav ikisi de > 0 olanlar (ortalamaya göre) =="]
    iyi = s[(s.egitim > 0) & (s.sinav > 0) & (s.n >= 100)].sort_values("ort", ascending=False)
    out.append(iyi[kol].round(2).head(25).to_string(index=False) if len(iyi) else "  YOK")
    out += ["", "== En iyi 15 (n ≥ 100), sınava bakmadan =="]
    out.append(s[s.n >= 100].sort_values("ort", ascending=False)[kol].round(2).head(15).to_string(index=False))
    out += ["", "== Giriş saatine göre (dön+5 · stop8/tepe · G30 · D20) =="]
    y = t[(t.giris == "dön+5") & (t.cikis == "stop8/tepe") & (t.G == 30) & (t.D == 20)]
    y = y.assign(dilim=pd.cut(y.saat, [9.5, 10.5, 11.5, 12.5, 13.5, 15.1]))
    out.append(y.groupby("dilim", observed=True)["R"].agg(["size", "mean"]).round(2).to_string())
    d = t[(t.giris == "dipte") & (t.cikis == "stop8/+10")]
    for (g_, d_) in ((30, 10), (50, 10), (20, 15)):
        x = d[(d.G == g_) & (d.D == d_)]
        out += ["", f"== dipte · stop8/+10 · G{g_} D{d_} — dayanıklılık =="]
        for m in (0.7, 1.0, 1.5, 2.0):
            out.append(f"  maliyet {m:.1f}: ort {(x.R + MALIYET - m).mean():+.2f}")
        bant = pd.cut(x.fiyat, [0, 1, 2, 5, 1e9], labels=["<1$", "1–2$", "2–5$", "5$+"])
        out.append(x.groupby(bant, observed=True)["R"].agg(["size", "mean"]).round(2).to_string())
        lik = pd.cut(x.dolar30, [-1, 50e3, 200e3, 1e6, 1e12], labels=["<50k$", "50–200k$", "200k–1M$", "1M$+"])
        out.append("  son 30 dk dolar hacmi:")
        out.append(x.groupby(lik, observed=True)["R"].agg(["size", "mean"]).round(2).to_string())
        sa = pd.cut(x.saat, [9.5, 10.5, 11.5, 12.5, 13.5, 15.1])
        out.append("  giriş saati:")
        out.append(x.groupby(sa, observed=True)["R"].agg(["size", "mean"]).round(2).to_string())
        top = x.R.sort_values(ascending=False)
        out.append(f"  en iyi %1 işlem hariç ort {top.iloc[len(top) // 100:].mean():+.2f} · medyan {x.R.median():+.2f}")
    return "\n".join(out)


def main() -> None:
    gunluk = pd.read_pickle(VERI / "gunluk.pkl")
    onceki = {(s, str(d)): pc for s, d, pc in zip(gunluk.symbol, gunluk.day, gunluk.prev_close)}
    dosyalar = sorted((VERI / "dk").glob("*.pkl"))
    with ProcessPoolExecutor() as ex:
        satir = [r for parca in ex.map(gun_isle, [(p, onceki) for p in dosyalar], chunksize=4) for r in parca]
    t = pd.DataFrame(satir)
    t.to_pickle(KOK / "sonuc" / "v_donus.pkl")
    txt = rapor(t)
    RAPOR.write_text(txt, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
