"""TradingView "en çok yükselenler" listesindeki hisselerde üç sistem (11 Ara 2026, kullanıcı isteği).

  A  eski yüksek GİR   : Swing tetiği + hacim 2× · sinyal günün ilki · GİR = sinyal ≥ 11:30, gün ≤ %20, kırmızı ≤ 0,43
  V2 YUKSEK v2 (ekle.txt): backtest/yuksek_v2.py varyantları (5dk açık/kapalı, 0,5 ATR geri limit, 1,5 ATR stop, 2R)
("yüksek GİR 2" kolu 11 Ara'da kaldırıldı — kullanıcı eski yüksek'te kaldı; o koşunun sonucu sonuc/gainers_test.txt'de.)
Giriş/çıkış A: −%5 limit (limitin %0,5 altına inmeli) 30 mum · +5 / −8 kapanış stopu · 15:59. Maliyet %0,7.

Liste: scanner.tradingview.com (gainers sayfasıyla aynı sıralama: değişim azalan, birincil hisse, NASDAQ/NYSE/AMEX),
ilk LISTE_N hisse. Veri: Alpaca SIP 1 dk (04:00–16:00 NY), son GUN_SAYI işlem günü. DİKKAT: hisseler listeye
SONRADAN girdi (seçim yanlılığı) — liste günü sonuçları iyimser; diğer günler bu hisselerin sıradan günleri.

    py -m backtest.gainers_test [yenile]   → sonuc/gainers_test.{pkl,txt} (veri önbelleği sonuc/gainers_veri.pkl)
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402
from sistem.devam_takip import alpaca_mumlar  # noqa: E402
from sistem.liste_yenile import NY  # noqa: E402
from backtest import yuksek_coklu as YC  # noqa: E402
from backtest import yuksek_v2 as V2  # noqa: E402

KOK = Path(__file__).parent / "sonuc"
VERI = KOK / "gainers_veri.pkl"
SCAN_URL = "https://scanner.tradingview.com/america/scan"
LISTE_N, GUN_SAYI, MALIYET, KIRMIZI_MAX, GIR_GUN_MAX = 100, 25, 0.7, 0.43, 20.0
V2_SEC = [V2.VARYANTLAR[0], V2.VARYANTLAR[1]]   # B: 5dk kapalı · C: 5dk açık (ATR geri, dokunma dolumu)


def gainers() -> pd.DataFrame:
    q = {"columns": ["name", "close", "change", "volume", "market_cap_basic"], "range": [0, LISTE_N],
         "markets": ["america"], "sort": {"sortBy": "change", "sortOrder": "desc"},
         "filter": [{"left": "type", "operation": "equal", "right": "stock"},
                    {"left": "is_primary", "operation": "equal", "right": True},
                    {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]}]}
    r = requests.post(SCAN_URL, data=json.dumps(q), headers={"Content-Type": "text/plain"}, timeout=20)
    r.raise_for_status()
    rows = [{"sym": x["d"][0], "fiyat": x["d"][1], "degisim": x["d"][2], "hacim": x["d"][3], "pd": x["d"][4]}
            for x in r.json()["data"]]
    return pd.DataFrame(rows)


def veri_indir(semboller: list[str]) -> pd.DataFrame:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    bas = datetime.now(NY) - timedelta(days=GUN_SAYI * 7 // 5 + 6)
    bars = alpaca_mumlar(semboller, bas)
    if not bars:
        raise SystemExit("Alpaca verisi gelmedi (.env ALPACA_API_KEY / ALPACA_SECRET_KEY?)")
    rows = [{"sym": s, "timestamp": b["t"], "open": b["o"], "high": b["h"], "low": b["l"], "close": b["c"],
             "volume": b["v"]} for s, bl in bars.items() for b in bl]
    d = pd.DataFrame(rows)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert(NY)
    return d.sort_values(["sym", "timestamp"]).reset_index(drop=True)


def yuksek_islem(x: pd.DataFrame, pc: float) -> dict | None:
    Y.GUNLUK_MAX = 1
    ts = x["timestamp"]
    s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    dks = np.array([int(t.timestamp() // 60) for t in ts])
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    bas = int(ts.iloc[0].replace(hour=4, minute=0).timestamp() // 60)
    idx = Y.yuksek_sinyalleri(dks, o, h, l, c, v, S.gostergeler(o, h, l, c, v), pc, bas)
    if not idx:
        return None
    i = idx[0]
    gun = (c[i] / pc - 1) * 100
    rec = {"saat": s[i], "gun": gun, "sinyal_c": c[i], "mfe": (h[i + 1:].max() / c[i] - 1) * 100 if i + 1 < len(c) else 0}
    if s[i] < 11.5 or gun > GIR_GUN_MAX:
        return rec | {"durum": "ALMA (saat/gün)"}
    r = YC._islem(o, h, l, c, s, i)
    if r is None:
        return rec | {"durum": "dolmadı"}
    if r["kirmizi"] is None or r["kirmizi"] > KIRMIZI_MAX:
        return rec | {"durum": "ALMA (sert geri çekilme)", "r_alma": r["r"] - MALIYET}
    return rec | {"durum": "GİR", "R": r["r"] - MALIYET, "giris": r["giris"]}


def gun_ozeti(x: pd.DataFrame, pc: float, adv: float | None) -> dict:
    """Grafik hareketi: gap, gün tepesi / saati, kapanışın tepeden uzaklığı, VWAP, premarket tepesi, göreli hacim."""
    ts = x["timestamp"]
    s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
    rth = s >= 9.5
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = x["volume"].to_numpy(float)
    if not rth.any():
        return {}
    ho, hh, hc, hv = o[rth], h[rth], c[rth], v[rth]
    k = int(hh.argmax())
    vwap = (np.cumsum(hc * hv) / np.maximum(np.cumsum(hv), 1e-9))[-1]
    g = S.gostergeler(o, h, l, c, v)
    d = np.diff(c, prepend=c[0])
    ag, al = S._rma(np.where(d > 0, d, 0.0), 14), S._rma(np.where(d < 0, -d, 0.0), 14)
    rsi = 100 - 100 / (1 + ag / np.maximum(al, 1e-12))
    pm = ~rth
    return {"gap": (ho[0] / pc - 1) * 100, "pm_tepe": (h[pm].max() / pc - 1) * 100 if pm.any() else np.nan,
            "tepe": (hh[k] / pc - 1) * 100, "tepe_saat": s[rth][k], "kapanis": (hc[-1] / pc - 1) * 100,
            "tepeden": (hc[-1] / hh[k] - 1) * 100, "vwap_ustu": hc[-1] > vwap,
            "rvol": hv.sum() / adv if adv else np.nan, "rsi_max": float(np.nanmax(rsi[rth])),
            "atr_y": float(np.nanmedian(g.atr[rth] / hc * 100)), "dolar_hacim": float((hc * hv).sum())}


def calistir(d: pd.DataFrame, liste: pd.DataFrame) -> pd.DataFrame:
    h_ = d["timestamp"].dt.hour   # gece seansı (20:00–04:00) ve hafta sonu mumları dışarı
    d = d[(h_ >= 4) & (h_ < 16) & (d["timestamp"].dt.day_of_week < 5)].assign(gun=lambda z: z["timestamp"].dt.date)
    kap = (d[d["timestamp"].dt.hour < 16].groupby(["sym", "gun"]).agg(close=("close", "last"), vol=("volume", "sum"))
           .reset_index().sort_values(["sym", "gun"]))
    kap["pc"] = kap.groupby("sym")["close"].shift(1)
    kap["adv"] = kap.groupby("sym")["vol"].transform(lambda s_: s_.shift(1).rolling(20, 3).mean())
    kap = kap.set_index(["sym", "gun"])
    son_gun = d.loc[d["timestamp"].dt.hour >= 15, "gun"].max()   # bugünün premarket'ı liste günü sayılmasın
    d = d[d["gun"] <= son_gun]
    out = []
    for (sym, gun), x in d.groupby(["sym", "gun"], sort=False):
        x = x[x["timestamp"].dt.hour < 16]
        pc = kap.loc[(sym, gun), "pc"]
        if len(x) < 60 or not np.isfinite(pc) or pc <= 0:
            continue
        taban = {"sym": sym, "tarih": gun, "liste_gunu": gun == son_gun, "pc": pc,
                 **gun_ozeti(x, pc, kap.loc[(sym, gun), "adv"])}
        r = yuksek_islem(x, pc)
        if r:
            out.append(taban | {"sistem": "A eski yüksek GİR"} | r)
        g = V2.gostergeler(x.reset_index(drop=True), pc)
        if g["ortak"].any():
            for ad, b5, gr, dl in V2_SEC:
                for r in V2.v2_islemler(g, b5, gr, dl):
                    rr = {"saat": r["saat"], "gun": r["gun"], "mfe": r["mfe"], "sinyal_c": r["sinyal_c"]}
                    if r["doldu"]:
                        rr |= {"durum": "GİR", "R": r["r"] - MALIYET, "neden": r["neden"], "giris": r["giris"]}
                    else:
                        rr |= {"durum": "dolmadı"}
                    out.append(taban | {"sistem": "V2 " + ad.split("·", 1)[1].strip()} | rr)
        out.append(taban | {"sistem": "_gun"})
    return pd.DataFrame(out)


def rapor(t: pd.DataFrame, liste: pd.DataFrame) -> str:
    buf = io.StringIO()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    with redirect_stdout(buf):
        son = t["tarih"].max()
        print(f"Liste: TradingView en çok yükselenler ilk {len(liste)} · liste günü {son} · veri {t['tarih'].min()}–{son}"
              f" · {t[t.sistem == '_gun'].sym.nunique()} hissede 1 dk veri. Maliyet %{MALIYET}. İşlem başı NET %.\n")
        for baslik, m in (("LİSTE GÜNÜ (seçim yanlılığı: hisseler o gün yükseldiği için listede)", t.liste_gunu),
                          ("ÖNCEKİ GÜNLER (aynı hisselerin sıradan günleri — daha adil)", ~t.liste_gunu),
                          ("TÜMÜ", t.liste_gunu | ~t.liste_gunu)):
            print("══", baslik)
            x = t[m & (t.sistem != "_gun")]
            sat = []
            for ad, y in x.groupby("sistem"):
                gir = y[y.durum == "GİR"]
                sat.append({"sistem": ad, "sinyal": len(y), "GİR": len(gir), "ort": gir.R.mean(), "toplam": gir.R.sum(),
                            "kazan%": (gir.R > 0).mean() * 100 if len(gir) else np.nan,
                            "medyan": gir.R.median(), "en kötü": gir.R.min(), "hisse": gir.sym.nunique()})
            print(pd.DataFrame(sat).set_index("sistem").round(2).to_string(), "\n")
        print("══ LİSTE GÜNÜ — hisse hisse grafik özeti ve sinyaller")
        g = t[(t.sistem == "_gun") & t.liste_gunu].set_index("sym")
        s = t[(t.sistem != "_gun") & t.liste_gunu]
        kol = ["gap", "pm_tepe", "tepe", "tepe_saat", "kapanis", "tepeden", "vwap_ustu", "rvol", "rsi_max", "atr_y"]
        for sym in g.sort_values("kapanis", ascending=False).index:
            r = g.loc[sym]
            sat = " · ".join(f"{a}: {_yaz(b)}" for a, b in s[s.sym == sym].set_index("sistem").iterrows())
            print(f"{sym:6} " + " ".join(f"{k}={_f(r[k])}" for k in kol) + (f"\n       {sat}" if sat else ""))
    return buf.getvalue()


def _f(x) -> str:
    if isinstance(x, (bool, np.bool_)):
        return "E" if x else "H"
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.1f}"


def _yaz(r) -> str:
    sa = f"{int(r.saat):02d}:{int(round(r.saat % 1 * 60)):02d}"
    return f"{sa} gün%{r.gun:.0f} {r.durum}" + (f" {r.R:+.1f}" if pd.notna(r.get("R")) else "")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    liste = gainers()
    KOK.mkdir(exist_ok=True)
    if "yenile" in sys.argv[1:] or not VERI.exists():
        d = veri_indir(liste["sym"].tolist())
        d.to_pickle(VERI)
        liste.to_pickle(KOK / "gainers_liste.pkl")
    else:
        d = pd.read_pickle(VERI)
        liste = pd.read_pickle(KOK / "gainers_liste.pkl")
    t = calistir(d, liste)
    t.to_pickle(KOK / "gainers_test.pkl")
    yazi = rapor(t, liste)
    (KOK / "gainers_test.txt").write_text(yazi, encoding="utf-8")
    print(yazi)


if __name__ == "__main__":
    main()
