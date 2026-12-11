"""Sıfırdan sistem araştırması (30 Kas 2026) — 1 yıl data_tam, mevcut 'yüksek' GİR ile karşılaştırma.

A) Opening Range Breakout · "Stocks in Play" (Zarattini–Barbon–Aziz 2024) — kendi evrenimize uyarlanmış:
   * Aday: önceki kapanış 0,2–40 $, AÇILIŞTA veya PREMARKET tepesinde ≥ +%5 (09:30'da bilinen bilgi → yanlılık yok;
     data_tam dakika verisi bu hisselerin hepsini içerir). Aşağı gap'ler veride yok → sadece yukarı gap'liler.
   * İlk 5 dk mumu (09:30–09:34): yeşil → tepesi kırılınca LONG, kırmızı → dibi kırılınca SHORT. Doji → işlem yok.
   * Stop: giriş − k × ATR14 (makalede k = 0,10) veya açılış aralığının diğer ucu. Çıkış: stop ya da 15:59 kapanış.
   * "Oyunda" sıralaması: ilk 5 dk hacmi / önceki 20 gün ort. günlük hacim → günde en yüksek 20 hisse.
   * Makale filtresi: açılış ≥ 5 $, ort. hacim ≥ 1M, ATR ≥ 0,50 $.
B) Gün içi saat kontrol noktaları (12:00 … 15:30): gün ≥ %5 olan hisselerde o andan kapanışa/ertesi açılışa getiri
   → "öğleden sonra momentumu" ve "gece tutma" fikirleri. Gün ≥ %5 şartı o anda bilinir → yanlılık yok.
C) Tüm piyasa günlük veri: büyük yükselişle kapanan hisse ertesi gün (açılışta sat / gün boyu short).

Maliyet (mevcut testlerle aynı): normal seans gidiş-dönüş %0,7, short +%0,5. Eğitim < 2026-06-11 ≤ sınav.

    py -m backtest.sifirdan            → sonuc/sifirdan.pkl (ham), rapor ayrı: py -m backtest.sifirdan_rapor
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).parent
VERI = KOK / "data_tam"
CIKTI = KOK / "sonuc" / "sifirdan.pkl"
FIYAT_MIN, FIYAT_MAX, ESIK = 0.20, 40.0, 0.05
ATR_KAT = (0.10, 0.25, 0.50)
KONTROL = (12.0, 13.0, 14.0, 15.0, 15.5)          # NY saat (ondalık)


def gunluk_ozellik() -> pd.DataFrame:
    """Önceki günlere dayanan ATR14 / ort. hacim (o günü içermez) + ertesi gün açılış/kapanış."""
    g = pd.read_pickle(VERI / "gunluk.pkl").sort_values(["symbol", "day"]).reset_index(drop=True)
    grp = g.groupby("symbol", observed=True)
    onceki_kap = grp["close"].shift(1)
    tr = np.maximum(g["high"] - g["low"], np.maximum((g["high"] - onceki_kap).abs(), (g["low"] - onceki_kap).abs()))
    g["atr14"] = tr.groupby(g["symbol"]).transform(lambda x: x.shift(1).rolling(14, min_periods=10).mean())
    g["ort_hacim"] = grp["volume"].transform(lambda x: x.shift(1).rolling(20, min_periods=10).mean())
    g["ertesi_acilis"] = grp["open"].shift(-1)
    g["ertesi_kapanis"] = grp["close"].shift(-1)
    g["ertesi_gun"] = grp["day"].shift(-1)
    pm = pd.read_pickle(VERI / "saatlik.pkl")[["symbol", "day", "pm"]]
    return g.merge(pm, on=["symbol", "day"], how="left")


def _orb_tek(o, h, l, c, ts_dk, or_h, or_l, yon: str, atr: float) -> dict | None:
    """09:35 sonrası mumlarda kırılım + stop simülasyonu. Dönüş: her stop türü için brüt % ve risk %."""
    if yon == "long":
        idx = np.nonzero(h >= or_h)[0]
    else:
        idx = np.nonzero(l <= or_l)[0]
    if not len(idx):
        return None
    i = idx[0]
    giris = max(or_h, o[i]) if yon == "long" else min(or_l, o[i])
    out = {"giris": giris, "giris_dk": int(ts_dk[i])}
    stoplar = {f"atr{k:g}": k * atr for k in ATR_KAT}
    stoplar["aralik"] = (giris - or_l) if yon == "long" else (or_h - giris)
    for ad, mesafe in stoplar.items():
        if not mesafe or mesafe <= 0:
            out[f"r_{ad}"] = np.nan
            out[f"risk_{ad}"] = np.nan
            continue
        if yon == "long":
            stop = giris - mesafe
            vur = np.nonzero(l[i:] <= stop)[0]
            cikis = min(stop, o[i + vur[0]]) if len(vur) and vur[0] > 0 else (stop if len(vur) else c[-1])
            r = (cikis / giris - 1) * 100
        else:
            stop = giris + mesafe
            vur = np.nonzero(h[i:] >= stop)[0]
            cikis = max(stop, o[i + vur[0]]) if len(vur) and vur[0] > 0 else (stop if len(vur) else c[-1])
            r = (1 - cikis / giris) * 100
        out[f"r_{ad}"] = r
        out[f"risk_{ad}"] = mesafe / giris * 100
    return out


def _kontrol_satirlari(sym, gun, ts_s, o, h, l, c, v, vw, onceki_kap, gunluk_sat) -> list[dict]:
    """B: saat kontrol noktalarında durum + o andan kapanışa / ertesi güne getiri."""
    rows = []
    rth = (ts_s >= 9.5) & (ts_s < 16.0)
    if rth.sum() < 30:
        return rows
    kap = c[rth][-1]
    h_r, l_r, c_r, ts_r = h[rth], l[rth], c[rth], ts_s[rth]
    pv = np.cumsum(vw[rth] * v[rth])
    vv = np.cumsum(v[rth])
    tepe_kum = np.maximum.accumulate(h_r)
    for T in KONTROL:
        k = np.nonzero(ts_r < T)[0]
        if not len(k):
            continue
        k = k[-1]
        if T - ts_r[k] > 0.25:          # son 15 dk işlem yok → likit değil
            continue
        p = c_r[k]
        gun_T = (p / onceki_kap - 1) * 100
        if gun_T < ESIK * 100:
            continue
        sonra_l = l_r[k + 1:]
        stop8 = np.nonzero(sonra_l <= p * 0.92)[0]
        r_kap = (kap / p - 1) * 100
        rows.append({
            "gun_tarih": gun, "sym": sym, "T": T, "fiyat": p, "gun": gun_T,
            "vwap_uz": (p / (pv[k] / vv[k]) - 1) * 100 if vv[k] else np.nan,
            "hod_uz": (p / tepe_kum[k] - 1) * 100,
            "dolar_hacim": float(pv[k]),
            "son30": (p / c_r[max(0, k - 30)] - 1) * 100,
            "r_kap": r_kap,
            "r_stop8": -8.0 if len(stop8) else r_kap,
            "r_gece": ((gunluk_sat["ertesi_acilis"] / p - 1) * 100) if pd.notna(gunluk_sat["ertesi_acilis"]) else np.nan,
            "r_ertesi_kap": ((gunluk_sat["ertesi_kapanis"] / p - 1) * 100) if pd.notna(gunluk_sat["ertesi_kapanis"]) else np.nan,
        })
    return rows


def gun_isle(args) -> tuple[list[dict], list[dict]]:
    gun, tablo = args
    yol = VERI / "dk" / f"{gun}.pkl"
    if not yol.exists():
        return [], []
    d = pd.read_pickle(yol)
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].isin(tablo.index)]
    orb, kontrol = [], []
    for sym, x in d.groupby("symbol", sort=False):
        t = tablo.loc[sym]
        ts = x["timestamp"]
        ts_s = (ts.dt.hour + ts.dt.minute / 60).to_numpy()
        o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        v, vw = x["volume"].to_numpy(float), x["vwap"].to_numpy(float)
        kontrol += _kontrol_satirlari(sym, gun, ts_s, o, h, l, c, v, vw, t["prev_close"], t)
        # A: ORB — sadece 09:30'da bilinen +%5 (açılış veya premarket)
        if not t["orb_aday"]:
            continue
        ilk5 = (ts_s >= 9.5) & (ts_s < 9.5 + 5 / 60)
        sonra = (ts_s >= 9.5 + 5 / 60) & (ts_s < 16.0)
        if not ilk5.any() or sonra.sum() < 5 or not (ts_s[ilk5][0] < 9.5 + 1 / 60):
            continue
        or_o, or_c = o[ilk5][0], c[ilk5][-1]
        or_h, or_l, v5 = h[ilk5].max(), l[ilk5].min(), v[ilk5].sum()
        if or_c == or_o or not np.isfinite(t["atr14"]):
            continue
        yon = "long" if or_c > or_o else "short"
        ts_dk = (ts[sonra].astype("int64") // 60_000_000_000).to_numpy()
        r = _orb_tek(o[sonra], h[sonra], l[sonra], c[sonra], ts_dk, or_h, or_l, yon, t["atr14"])
        if r is None:
            continue
        orb.append({"gun_tarih": gun, "sym": sym, "yon": yon, "acilis": or_o, "gap": t["gap"], "pm_gap": t["pm_gap"],
                    "atr14": t["atr14"], "ort_hacim": t["ort_hacim"], "v5": v5,
                    "rel5": v5 / t["ort_hacim"] if t["ort_hacim"] else np.nan, **r})
    return orb, kontrol


def main() -> None:
    g = gunluk_ozellik()
    g = g[(g["day"] >= date(2025, 11, 3)) & g["prev_close"].between(FIYAT_MIN, FIYAT_MAX)].copy()
    g["gap"] = (g["open"] / g["prev_close"] - 1) * 100
    g["pm_gap"] = (g["pm"] / g["prev_close"] - 1) * 100
    g["orb_aday"] = (g["gap"] >= ESIK * 100) | (g["pm_gap"] >= ESIK * 100)
    gunler = sorted(p.stem for p in (VERI / "dk").glob("*.pkl"))
    isler = []
    for gs in gunler:
        gd = date.fromisoformat(gs)
        x = g[g["day"] == gd].drop_duplicates("symbol").set_index("symbol")
        isler.append((gd, x[["prev_close", "atr14", "ort_hacim", "gap", "pm_gap", "orb_aday",
                             "ertesi_acilis", "ertesi_kapanis"]]))
    orb, kontrol = [], []
    with ProcessPoolExecutor(10) as ex:
        for n, (a, b) in enumerate(ex.map(gun_isle, isler), 1):
            orb += a
            kontrol += b
            if n % 25 == 0:
                print(f"{n}/{len(isler)} gün · ORB {len(orb)} · kontrol {len(kontrol)}", flush=True)
    # C: tüm piyasa günlük — büyük yükselişle kapanan → ertesi gün
    gc = g.assign(gun=(g["close"] / g["prev_close"] - 1) * 100,
                  tepe_uz=(g["close"] / g["high"] - 1) * 100,
                  r_gece=(g["ertesi_acilis"] / g["close"] - 1) * 100,
                  r_ertesi=(g["ertesi_kapanis"] / g["ertesi_acilis"] - 1) * 100,
                  dolar=g["close"] * g["volume"])
    gc = gc[(gc["gun"] >= 10) & gc["ertesi_acilis"].notna()]
    pd.to_pickle({"orb": pd.DataFrame(orb), "kontrol": pd.DataFrame(kontrol),
                  "gunluk": gc[["symbol", "day", "close", "gun", "tepe_uz", "dolar", "r_gece", "r_ertesi"]]}, CIKTI)
    print("bitti", len(orb), len(kontrol), len(gc))


if __name__ == "__main__":
    sys.exit(main())
