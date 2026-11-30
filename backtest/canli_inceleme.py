"""Canlı takipçinin gerçek sinyallerini inceler (29 Kas 2026).

filtreler/devam_takip.log'daki 'yüksek' sinyalleri (TV alarmı + Python taraması) → Alpaca SIP 1 dk mumları →
canlı kuralla birebir aynı simülasyon (sistem/yuksek.degerlendir: −%5 geri çekilme, 30 dk, yarısı +5, kalanı +20,
kapanış stopu −8, 16:00) → sinyal ve dolum anındaki teknik özellikler → kazanan / kaybeden karşılaştırması.

    py -m backtest.canli_inceleme [--bas 2026-11-09]   → sonuc/canli_inceleme.txt + .csv
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import time as _time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK.parent))
from sistem import geri_al as G  # noqa: E402
from sistem import sinyal as S  # noqa: E402
from sistem import yuksek as Y  # noqa: E402

NY, TR = ZoneInfo("America/New_York"), ZoneInfo("Europe/Istanbul")
LOG = KOK.parent / "filtreler" / "devam_takip.log"
ONBELLEK = KOK / "data_canli"
CSV = KOK / "sonuc" / "canli_inceleme.csv"
URL = "https://data.alpaca.markets/v2/stocks/bars"
MALIYET = 0.7          # % gidiş-dönüş (spread + kayma), backtest/yuksek2_ara.py ile aynı
GERI_ARA_DK = 90       # sinyal mumunu log zamanından geriye bu kadar ara

RE_TV = re.compile(r"YÜKSEK \(TV alarmı\) (\S+) @ ([\d.]+) · geri çekilme ([\d.]+)(?: · ALMA: (.*))?$")
RE_PY = re.compile(r"YÜKSEK \(Python taraması\) (\S+) @ ([\d.]+) · gün ([+-][\d.]+)% · geri çekilme ([\d.]+)")
RE_GIR = re.compile(r"GİR (\S+) @ ([\d.]+)")
RE_SAAT = re.compile(r"sinyal (\d\d):(\d\d)")


# ---------------------------------------------------------------- 1. log → sinyaller
def log_oku(bas: date) -> tuple[pd.DataFrame, set]:
    sinyal, gir = {}, set()
    with LOG.open(encoding="utf-8", errors="replace") as f:
        for satir in f:
            if len(satir) < 24 or satir[:10] < bas.isoformat():
                continue
            ts = datetime.strptime(satir[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TR).astimezone(NY)
            m_tv, m_py, m_g = RE_TV.search(satir), RE_PY.search(satir), RE_GIR.search(satir)
            if m_g:
                gir.add((ts.date(), m_g.group(1)))
                continue
            if m_tv:
                sym, fiyat, seviye, neden = m_tv.group(1), float(m_tv.group(2)), float(m_tv.group(3)), m_tv.group(4)
                kaynak = "TV"
            elif m_py:
                sym, fiyat, seviye, neden = m_py.group(1), float(m_py.group(2)), float(m_py.group(4)), None
                kaynak = "PY"
            else:
                continue
            anahtar = (ts.date(), sym, kaynak)
            if anahtar in sinyal:          # takipçi yeniden başlayınca aynı sinyal tekrar yazılır
                continue
            saat = RE_SAAT.search(neden or "")
            sinyal[anahtar] = {"gun": ts.date(), "sym": sym, "kaynak": kaynak, "fiyat": fiyat, "seviye": seviye,
                               "log_ts": ts, "log_saat": (int(saat.group(1)), int(saat.group(2))) if saat else None}
    return pd.DataFrame(sinyal.values()), gir


# ---------------------------------------------------------------- 2. Alpaca mumları (gün başına önbellek)
def _istek(semboller: list[str], bas: datetime, bit: datetime, h: dict) -> dict[str, list]:
    out, tok = {}, None
    while True:
        p = {"symbols": ",".join(semboller), "timeframe": "1Min", "start": bas.isoformat(), "end": bit.isoformat(),
             "limit": 10000, "adjustment": "raw", "feed": "sip"}   # canlıda görülen fiyat (sonradan split düzeltmesi yok)
        if tok:
            p["page_token"] = tok
        for deneme in range(4):
            r = requests.get(URL, params=p, headers=h, timeout=60)
            if r.status_code != 429:
                break
            _time.sleep(5 * (deneme + 1))
        r.raise_for_status()
        j = r.json()
        for s, b in (j.get("bars") or {}).items():
            out.setdefault(s, []).extend(b)
        tok = j.get("next_page_token")
        if not tok:
            return out


def mumlar(gun: date, semboller: list[str]) -> dict[str, pd.DataFrame]:
    yol = ONBELLEK / f"{gun}.pkl"
    eski = pickle.loads(yol.read_bytes()) if yol.exists() else {}
    eksik = [s for s in semboller if s not in eski]
    if eksik:
        h = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
        bas = datetime.combine(gun - timedelta(days=5), datetime.min.time(), NY).replace(hour=4)
        bit = datetime.combine(gun, datetime.min.time(), NY).replace(hour=20)
        alp = {s.split(":")[-1]: s for s in eksik if "/" not in s and "." not in s.split(":")[-1]}
        ham: dict[str, list] = {}
        liste = list(alp)
        for i in range(0, len(liste), 50):
            parca = liste[i:i + 50]
            try:
                ham.update(_istek(parca, bas, bit, h))
            except requests.HTTPError:          # bir sembol bozuksa tek tek dene
                for s in parca:
                    try:
                        ham.update(_istek([s], bas, bit, h))
                    except requests.HTTPError as e:
                        print(f"  {gun} {s}: {e}")
        for kisa, tam in alp.items():
            b = ham.get(kisa)
            if b:
                df = pd.DataFrame(b)
                df["dk"] = (pd.to_datetime(df.t, utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(minutes=1)
                eski[tam] = df[["dk", "o", "h", "l", "c", "v"]].sort_values("dk").reset_index(drop=True)
            else:
                eski[tam] = None
        ONBELLEK.mkdir(exist_ok=True)
        yol.write_bytes(pickle.dumps(eski))
    return {s: eski.get(s) for s in semboller}


# ---------------------------------------------------------------- 3. özellikler + simülasyon
def _dk(gun: date, saat: int, dakika: int) -> int:
    return int(datetime.combine(gun, datetime.min.time(), NY).replace(hour=saat, minute=dakika).timestamp() // 60)


def sinyal_mumu(dks, c, r: dict) -> int | None:
    if r["log_saat"]:
        hedef = _dk(r["gun"], *r["log_saat"])
        i = int(np.searchsorted(dks, hedef))
        return i if i < len(dks) and dks[i] == hedef else None
    son = int(r["log_ts"].timestamp() // 60)
    aday = np.where((dks <= son) & (dks >= son - GERI_ARA_DK) & (np.abs(c / r["fiyat"] - 1) < 0.003))[0]
    return int(aday[-1]) if len(aday) else None


def _rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = S._rma(np.maximum(d, 0), n), S._rma(np.maximum(-d, 0), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 - 100 / (1 + up / dn)


def sinyal_ozellikleri(dks, o, h, l, c, v, i: int, bas: int, onceki: float, onceki2: float | None) -> dict:
    g = S.gostergeler(o, h, l, c, v)
    vwap = np.cumsum(c[bas:] * v[bas:]) / np.maximum(np.cumsum(v[bas:]), 1e-9)
    mid = S.sma(c, S.BB_LEN)
    acilis = int(np.searchsorted(dks, _dk(datetime.fromtimestamp(dks[i] * 60, NY).date(), 9, 30)))
    pm = c[bas:acilis]
    t = datetime.fromtimestamp(dks[i] * 60, NY)
    hist = g.macd - g.macd_sig
    return {
        "saat": t.hour + t.minute / 60, "fiyat": c[i], "gunp": (c[i] / onceki - 1) * 100,
        "dun": (onceki / onceki2 - 1) * 100 if onceki2 else np.nan,
        "pm_gun": (pm[-1] / onceki - 1) * 100 if len(pm) else np.nan,
        "pm_tepe_uz": (c[i] / h[bas:acilis].max() - 1) * 100 if len(pm) else np.nan,
        "mom5": (c[i] / c[i - 5] - 1) * 100, "mom30": (c[i] / c[i - 30] - 1) * 100,
        "hacim_kat": v[i] / max(v[i - 30:i].mean(), 1e-9),
        "dolar30": float((c[i - 29:i + 1] * v[i - 29:i + 1]).sum()) / 1e6,
        "gun_dolar": float((c[bas:i + 1] * v[bas:i + 1]).sum()) / 1e6,
        "vwap_uz": (c[i] / vwap[i - bas] - 1) * 100, "e50_uz": (c[i] / g.e50[i] - 1) * 100,
        "adx": g.adx[i], "atr_y": g.atr[i] / c[i] * 100,
        "bbw": (g.bb_up[i] - mid[i]) * 2 / mid[i] * 100,
        "hod_uz": (c[i] / h[bas:i + 1].max() - 1) * 100, "rsi": _rsi(c)[i], "hist": hist[i] / c[i] * 100,
        "fitil": (h[i] - c[i]) / max(h[i] - l[i], 1e-9),
        "mum_ara": float(np.mean((h[i - 9:i + 1] - l[i - 9:i + 1]) / c[i - 9:i + 1])) * 100,
    }


def _mx(a) -> float:
    return float(a.max()) if len(a) else np.nan


def _mn(a) -> float:
    return float(a.min()) if len(a) else np.nan


def simule(dks, o, h, l, c, v, i: int, r: dict, sabah_gun: float) -> dict:
    gs = G.GeriSinyal(sym=r["sym"], ad="", tur=r["kaynak"], al_dk=int(dks[i]), al_fiyat=float(c[i]),
                      gun_degisim=sabah_gun, seviye=r["seviye"])
    Y.degerlendir(gs, dks, o, h, l, c, seans_son_dk=Y.seans_sonu_dk(int(dks[i])), simdi_dk=int(dks[-1]))
    son = Y.seans_sonu_dk(int(dks[i]))
    sonra = (dks > dks[i]) & (dks < son)
    out = {"durum": gs.durum, "kosu60": (_mx(h[sonra & (dks <= dks[i] + 60)]) / c[i] - 1) * 100}
    if gs.dolum_dk is None:
        return out
    k0 = int(np.searchsorted(dks, gs.dolum_dk))
    p = gs.dolum_fiyat
    if gs.durum == "hedef":
        R = 0.5 * Y.HEDEF1 + 0.5 * Y.HEDEF2
    else:
        cikis_k = int(np.searchsorted(dks, gs.sonuc_dk)) if gs.sonuc_dk else None
        cikis = gs.cikis_fiyat if gs.durum == "seans" else (c[cikis_k] if cikis_k is not None else c[dks < son][-1])
        kalan = (cikis / p - 1) * 100
        R = 0.5 * Y.HEDEF1 + 0.5 * kalan if gs.yari_dk is not None else kalan
    sonrasi = (dks >= gs.dolum_dk) & (dks < son)
    s60 = sonrasi & (dks <= gs.dolum_dk + 60)
    kirmizi = Y.kirmizi_orani(dks, o, c, int(dks[i]), gs.dolum_dk)
    obv, kij = Y.kalite(h[:k0], l[:k0], c[:k0], v[:k0])
    ara = slice(i + 1, k0)
    vw_s = S.gostergeler(o[:k0], h[:k0], l[:k0], c[:k0], v[:k0])
    out.update({
        "dolum": p, "dk_dolum": gs.dolum_dk - int(dks[i]), "R": R - MALIYET, "yari": gs.yari_dk is not None,
        "mfe60": (_mx(h[s60]) / p - 1) * 100, "mae60": (_mn(l[s60]) / p - 1) * 100,
        "kapanis": (c[sonrasi][-1] / p - 1) * 100 if sonrasi.any() else np.nan,
        "tepe_kapanis": (_mx(h[sonrasi]) / p - 1) * 100,
        "kirmizi": kirmizi, "obv": obv, "kijun": kij,
        "on_kosu": (max(c[i:k0].max(), c[i]) / c[i] - 1) * 100,
        "hacim_geri": float(v[ara].mean() / max(v[i], 1e-9)) if k0 - i > 1 else np.nan,
        "rsi_dolum": _rsi(c[:k0])[-1], "e50_dolum": (p / vw_s.e50[-1] - 1) * 100,
        "sure_dk": (gs.sonuc_dk or son) - gs.dolum_dk,
    })
    return out


def onceki_kapanislar(dks, c, gun: date) -> tuple[float | None, float | None]:
    t = pd.to_datetime(dks * 60, unit="s", utc=True).tz_convert(NY)
    rth = (t.time >= datetime.min.time().replace(hour=9, minute=30)) & (t.time < datetime.min.time().replace(hour=16))
    gunler = pd.Series(c[rth], index=t[rth].date)
    kap = gunler.groupby(level=0).last()
    kap = kap[kap.index < gun]
    return (float(kap.iloc[-1]) if len(kap) else None, float(kap.iloc[-2]) if len(kap) > 1 else None)


def isle(sinyaller: pd.DataFrame, gir: set) -> pd.DataFrame:
    satirlar = []
    for gun, grup in sinyaller.groupby("gun"):
        veri = mumlar(gun, sorted(grup.sym.unique()))
        print(f"{gun}: {len(grup)} sinyal, mum {sum(x is not None for x in veri.values())}/{len(veri)}")
        for r in grup.to_dict("records"):
            df = veri.get(r["sym"])
            if df is None or len(df) < 60:
                continue
            dks, o, h, l, c, v = (df[k].to_numpy(float) for k in ("dk", "o", "h", "l", "c", "v"))
            dks = dks.astype(np.int64)
            bas = int(np.searchsorted(dks, _dk(gun, 4, 0)))
            i = sinyal_mumu(dks, c, r)
            onceki, onceki2 = onceki_kapanislar(dks, c, gun)
            if i is None or i < 35 or i < bas or not onceki:
                continue
            oz = sinyal_ozellikleri(dks, o, h, l, c, v, i, bas, onceki, onceki2)
            sonuc = simule(dks, o, h, l, c, v, i, r, oz["gunp"])
            gs = G.GeriSinyal(sym="", ad="", tur="", al_dk=int(dks[i]), al_fiyat=c[i], gun_degisim=oz["gunp"],
                              seviye=r["seviye"])
            alma = Y.alma_nedeni(gs, sonuc.get("kirmizi"), "dolum" in sonuc)
            satirlar.append({**r, **oz, **sonuc, "alma": alma, "gir_canli": (gun, r["sym"]) in gir})
    t = pd.DataFrame(satirlar).drop(columns=["log_ts", "log_saat"], errors="ignore")
    t["gir"] = t.dolum.notna() & t.alma.isna()
    return t


# ---------------------------------------------------------------- 4. rapor
def ozet(t: pd.DataFrame, ad: str) -> str:
    if not len(t):
        return f"  {ad:<34} n=0"
    return (f"  {ad:<34} n={len(t):>4}  ort {t.R.mean():+6.2f}  medyan {t.R.median():+6.2f}  "
            f"kârlı %{(t.R > 0).mean() * 100:3.0f}  toplam {t.R.sum():+7.1f}  "
            f"hedef %{(t.durum == 'hedef').mean() * 100:3.0f}  stop %{(t.durum == 'stop').mean() * 100:3.0f}")


OZ = {"saat": "saat (NY)", "gunp": "gün % (sinyal)", "dun": "dün %", "pm_gun": "premarket %", "fiyat": "fiyat $",
      "mom5": "5 dk ivme %", "mom30": "30 dk ivme %", "hacim_kat": "hacim / 30 mum", "dolar30": "30 dk $M",
      "gun_dolar": "gün $M (sinyale kadar)", "vwap_uz": "VWAP uzaklık %", "e50_uz": "EMA50 uzaklık %",
      "adx": "ADX", "atr_y": "ATR %", "bbw": "BB genişlik %", "hod_uz": "gün tepesine %", "rsi": "RSI sinyal",
      "fitil": "sinyal mumu üst fitil", "mum_ara": "son 10 mum ort. aralık %",
      "dk_dolum": "dolum süresi dk", "kirmizi": "geri çekilme kırmızı oranı", "on_kosu": "dolum öncesi koşu %",
      "hacim_geri": "geri çekilme hacmi / sinyal", "rsi_dolum": "RSI dolum", "e50_dolum": "dolum EMA50 uzaklık %"}


def karsilastir(t: pd.DataFrame) -> list[str]:
    kaz, kay = t[t.R > 0], t[t.R <= 0]
    out = [f"  {'özellik':<30} {'kazanan medyan':>15} {'kaybeden medyan':>16}   fark"]
    for k, ad in OZ.items():
        a, b = kaz[k].median(), kay[k].median()
        out.append(f"  {ad:<30} {a:>15.2f} {b:>16.2f}   {'◀' if abs(a - b) > 0.25 * (abs(a) + abs(b) + 1e-9) else ''}")
    return out


def dilimler(t: pd.DataFrame, k: str, ad: str, n: int = 4) -> list[str]:
    x = t.dropna(subset=[k])
    if len(x) < 4 * n:
        return []
    q = pd.qcut(x[k], n, duplicates="drop")
    out = [f"  {ad}"]
    for aralik, g in x.groupby(q, observed=True):
        out.append(f"    {str(aralik):<24} n={len(g):>3}  ort {g.R.mean():+6.2f}  kârlı %{(g.R > 0).mean() * 100:3.0f}  "
                   f"toplam {g.R.sum():+7.1f}")
    return out


def tablo(t: pd.DataFrame) -> list[str]:
    out = []
    for r in t.itertuples():
        out.append(f"  {r.gun} {r.sym.split(':')[-1]:<6} {r.kaynak} {int(r.saat):02d}:{round(r.saat % 1 * 60):02d} "
                   f"gün {r.gunp:+5.0f}% fiyat {r.fiyat:7.3f} dolum {r.dk_dolum:3.0f}dk kırmızı "
                   f"{'—' if pd.isna(r.kirmizi) else f'{r.kirmizi:.2f}'} → {r.durum:<5} R {r.R:+6.1f} "
                   f"mfe60 {r.mfe60:+5.1f} mae60 {r.mae60:+5.1f} {'GİR' if r.gir else ('ALMA: ' + str(r.alma))[:40]}")
    return out


def rapor(t: pd.DataFrame) -> str:
    d = t[t.dolum.notna()].copy()
    gir = d[d.gir]
    s = [f"CANLI SİNYAL İNCELEMESİ — {t.gun.min()} … {t.gun.max()} · {t.gun.nunique()} işlem günü",
         f"Net % (maliyet %{MALIYET:g}) · yarısı +%{Y.HEDEF1:g}, kalanı +%{Y.HEDEF2:g}, kapanış stopu −%{G.STOP:g}, 16:00",
         "", f"Sinyal: {len(t)} (TV {sum(t.kaynak == 'TV')}, Python {sum(t.kaynak == 'PY')}) · dolan {len(d)} "
         f"· canlıda GİR bildirimi {int(t.gir_canli.sum())} · simülasyonda GİR {len(gir)}", "",
         "1) GRUPLAR", ozet(d, "dolan hepsi"), ozet(gir, "GİR (tüm seçim geçti)"),
         ozet(d[~d.gir], "ALMA (seçime takıldı)")]
    for neden, g in d[~d.gir].groupby(d.alma.str.extract(r"^(\w+ ?\w*)")[0]):
        s.append(ozet(g, f"  ALMA: {neden}"))
    s += [ozet(gir[gir.kaynak == "TV"], "GİR · TV alarmı"), ozet(gir[gir.kaynak == "PY"], "GİR · Python taraması"),
          ozet(gir[gir.gir_canli], "GİR · canlıda bildirim gitti"),
          ozet(gir[~gir.gir_canli], "GİR · simülasyonda var, canlıda yok"), "", "Gün gün GİR:"]
    for gun, g in gir.groupby("gun"):
        s.append(ozet(g, str(gun)))
    s += ["", "2) KAZANAN vs KAYBEDEN (GİR'ler, medyanlar)"] + karsilastir(gir)
    s += ["", "3) KAZANAN vs KAYBEDEN (dolan hepsi, medyanlar)"] + karsilastir(d)
    s += ["", "4) DİLİMLER — GİR"]
    for k, ad in OZ.items():
        s += dilimler(gir, k, ad)
    s += ["", "5) DİLİMLER — dolan hepsi (daha büyük örnek)"]
    for k, ad in OZ.items():
        s += dilimler(d, k, ad, 5)
    nd = t[t.dolum.isna()]
    s += ["", f"6) DOLMAYANLAR: {len(nd)} · sinyalden sonra 60 dk içindeki en yüksek: medyan {nd.kosu60.median():+.1f}% · "
          f"≥ +%10 koşan {int((nd.kosu60 >= 10).sum())}"]
    s += ["", "7) EN İYİ 15 GİR"] + tablo(gir.nlargest(15, "R"))
    s += ["", "8) EN KÖTÜ 15 GİR"] + tablo(gir.nsmallest(15, "R"))
    return "\n".join(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bas", default="2026-11-09")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(KOK.parent / ".env")
    sinyaller, gir = log_oku(date.fromisoformat(a.bas))
    t = isle(sinyaller, gir)
    t.to_csv(CSV, index=False, encoding="utf-8-sig")
    metin = rapor(t)
    CSV.with_suffix(".txt").write_text(metin, encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
