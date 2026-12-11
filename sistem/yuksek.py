"""'yüksek' sinyali — 11 Ara 2026'dan beri pine/yuksek_gir2.pine ("yüksek GİR 2", DENGELİ: hacim şartı açık) ile
aynı kural. Eski kural (pine/yuksek.pine: BB/ADX Swing tetiği şart, saat sınırı yok) TETIK_SART = True,
SINYAL_SAAT = None, ATR_MIN = None ile geri gelir. Siteye /yuksek sekmesi.

Sinyal (hisse başına günde en çok GUNLUK_MAX; SINYAL_SAAT–16:00 NY arasındaki İLK uyan mum):
  gün değişimi %GUN_MIN–GUN_MAX · son 5 mum ≥ +%MOM_MIN · MACD histogramı > 0 ve artıyor · kapanış seans VWAP'ı
  üstünde · hacim ≥ HACIM_KAT × önceki 30 mum ort. · Bollinger genişliği ≥ %BBW_MIN · ATR(14) ≥ fiyatın %ATR_MIN'i
Sonra geri çekilme alışı (geri_al.degerlendir ile aynı): 30 dk içinde sinyal kapanışı −%5 → AL,
hedef +%5, kapanış stopu −%8.

1 yıl (backtest/yuksek_gelistir.py, Kas 2025–Kas 2026, maliyet %0,7, +5/−8 tam çıkış, işlem başı NET %):
  eski yüksek GİR 1343 işlem +0,94 · bu kural (dengeli) 2027 işlem +1,16 (eğitim +1,04 / sınav +1,29), 13/13 ay,
  günde ~8. Kanıt değil.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from . import geri_al as G
from . import sinyal as S

GUN_MIN, GUN_MAX = 5.0, 40.0
MOM_MIN = 2.0
HACIM_KAT = 2.0
BBW_MIN = 3.0
GUNLUK_MAX = 1
# yüksek GİR 2 (11 Ara 2026, kullanıcı: dengeli + canlıda tam geçiş). None / False = o şart kapalı.
TETIK_SART = False                              # BB üst kesişi / ADX>25 başlangıcı (Swing 5dk AL'ı) şartı
HACIM_SART = True                               # dengeli: hacim ≥ HACIM_KAT × (False = geniş, günde ~15 sinyal)
ATR_MIN: float | None = 1.0                     # ATR(14) / kapanış % en az
SINYAL_SAAT: tuple[int, int] | None = (11, 30)  # sinyal bu saatten (NY) önce ARANMAZ — sabah sinyali günü kapatmaz
SINYAL_SON = (16, 0)
# TradingView alarmları eski 'yüksek' Pine'ından gelir (yeni kurala uymaz) → GİR'e alınmaz; Python taraması tüm piyasayı
# yeni kuralla tarıyor. True = eski davranış (alarm da GİR adayı olur).
TV_ALARM = False
# Ek filtre (3 Kas 2026, backtest/filtre_test.py, 43 gün): sinyal anında gün > %20 olanlar ort −%0,50
# (9 haftanın 3'ü +); ≤ %20 olanlar ort +%1,06 (9/9 hafta +), gün ≥ %10 alt kümesinde +%0,93.
# Sitede bu sinyaller "ALMA" diye işaretlenir (silinmez, ses/bildirim yok). Kapatmak için: None
FILTRE_GUN_MAX: float | None = 20.0
# Sinyal SONRASI seçim (8 Kas 2026, kullanıcı fikri; backtest/yuksek_sonfiltre.py, 1 yıl, 6888 dolan işlem, NET %):
# Pine değişmez — GİR sadece: gün ≤ FILTRE_GUN_MAX · sinyal ≥ FILTRE_SAAT (NY) · SAKİN geri çekilme = sinyal ile
# dolum arasındaki mumların en çok FILTRE_KIRMIZI_MAX'i kırmızı. Eğitim +1,06 (8/8 ay) · sınav +0,99 (6/6 ay);
# yüksek'in hepsi −0,68 / −0,68. Arada mum yoksa (tek mumda sert düşüş) ALMA: o grup −1,03. Kapatmak için: None
FILTRE_SAAT: tuple[int, int] | None = (11, 30)
FILTRE_KIRMIZI_MAX: float | None = 0.43
# Yarı-yarı çıkış (3–4 Kas 2026, backtest/kosu.py + yuksek_bt.py): koşan hissede pozisyonun yarısı içeride kalsın.
# Alış → yüksek ≥ +HEDEF1 → YARISI satılır ("yarim") → yüksek ≥ +HEDEF2 → kalan da satılır ("hedef").
# Kapanış < alış −%STOP (G.STOP) → kalan satılır ("stop"). Gerçekçi 43 günde (gün ≤ 20): +5 → +0,22%, yarı/yarı → +0,48%.
HEDEF1 = 5.0
HEDEF2 = 20.0
# Seans sonu (4 Kas 2026): Pine 15:59 mumunda, kağıt hesap 15:55'te kapatıyor; site de 16:00'dan sonraki mumlara
# (seans sonrası işlem) bakmasın — yoksa WORX 3 Kas gibi 19:49'daki koşuyu "hedef" sayıp sonucu iyi gösterir.
SEANS_SON = (16, 0)
NY = ZoneInfo("America/New_York")


def seans_sonu_dk(al_dk: int) -> int:
    """Sinyalin NY gününün 16:00'ı (epoch dakika). Sinyal 16:00'dan sonraysa o günün 16:00'ı → işlem yok."""
    t = datetime.fromtimestamp(al_dk * 60, NY).replace(hour=SEANS_SON[0], minute=SEANS_SON[1], second=0, microsecond=0)
    return int(t.timestamp() // 60)


# GİR kalite etiketi (8 Kas 2026, backtest/yuksek_gosterge.py): karar anında (dolumdan önceki mum) OBV > EMA20(OBV)
# ve kapanış > Kijun-sen(26) olan GİR'ler daha iyi (OBV: +1,19/+1,24 vs +0,45/+0,02; Kijun: +1,40/+1,16 vs +0,36/+0,50)
# ama şart yapılınca işlem ~%30 azalıp toplam düşüyor → sadece ETİKET, eleme yapmaz.
KALITE_OBV_EMA, KALITE_KIJUN = 20, 26


def kalite(h, l, c, v) -> tuple[bool | None, bool | None]:
    """Son mumda (OBV > EMA20(OBV), kapanış > Kijun-sen). Yeterli mum yoksa (None, None)."""
    if len(c) < max(KALITE_OBV_EMA, KALITE_KIJUN) + 1:
        return None, None
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)
    obv_ema = S.ema(obv, KALITE_OBV_EMA)
    kijun = (h[-KALITE_KIJUN:].max() + l[-KALITE_KIJUN:].min()) / 2
    return bool(obv[-1] > obv_ema[-1]), bool(c[-1] > kijun)


# GİR öncelik etiketi (29 Kas 2026, backtest/canli_inceleme.py + 1 yıllık yuksek_sonfiltre.pkl ile doğrulandı):
# sinyal ≥ 12:30 NY ve sinyal mumunda ATR ≥ %1 olan GİR'ler belirgin daha iyi. Canlı 9–27 Kas (58 GİR):
# güçlü +3,01 (n=33, %79 kârlı) / zayıf −0,13 (n=25). 1 yıl (723 GİR, +5/−8): saat ≥ 12:30 +1,26 vs +0,40;
# ATR ≥ %1 +1,20 vs +0,37 — iki dönemde (eğitim/sınav) de aynı yönde. Zayıf grup 1 yılda hâlâ hafif artıda olduğu
# için ELEMEZ, sadece etiket (Telegram + site). Kapatmak için: ONCELIK_SAAT = None ve ONCELIK_ATR = None
ONCELIK_SAAT: tuple[int, int] | None = (12, 30)
ONCELIK_ATR: float | None = 1.0


def atr_yuzde(h, l, c, o, v) -> float | None:
    """Son mumda ATR(14) / kapanış %. Yeterli mum yoksa None."""
    if len(c) < S.DI_LEN + 2:
        return None
    a = S.gostergeler(o, h, l, c, v).atr[-1]
    return None if not np.isfinite(a) or not c[-1] else float(a / c[-1] * 100)


# GİR 'aşırı uzamış' uyarısı (30 Kas 2026, backtest/canli_kural_testi.py): sinyal mumunda fiyat EMA50'den > %13 uzak
# VEYA BB genişliği > %19 VEYA son 10 mumun ort. (yüksek−düşük)/kapanış > %3 olan GİR'ler 1 yılda (n=37/723)
# ort −0,87 (eğitim −1,34 / sınav −0,18, 5/11 ay artı); kalan 686 GİR +1,13. Az örnek → ELEMEZ, sadece uyarı.
# Canlıda (9–27 Kas, tüm dolanlar) aynı gruplar −4,3…−5,1. Kapatmak için UZAMA_E50 = UZAMA_BB = UZAMA_ARALIK = None.
UZAMA_E50: float | None = 13.0
UZAMA_BB: float | None = 19.0
UZAMA_ARALIK: float | None = 3.0
UZAMA_ARALIK_MUM = 10


def uzama(h, l, c) -> str | None:
    """Sinyal mumunda (son mum) aşırı uzama nedenleri, '; ' ile; '' = uzamamış; yeterli mum yoksa None."""
    c = np.asarray(c, float)
    if len(c) < max(S.EMA_LEN, S.BB_LEN, UZAMA_ARALIK_MUM):
        return None
    h, l = np.asarray(h, float), np.asarray(l, float)
    e50 = S.ema(c, S.EMA_LEN)[-1]
    mid = S.sma(c, S.BB_LEN)[-1]
    bbw = 2 * S.BB_MULT * S.stdev(c, S.BB_LEN)[-1] / mid * 100
    n = UZAMA_ARALIK_MUM
    aralik = float(((h[-n:] - l[-n:]) / c[-n:]).mean() * 100)
    e50_uz = (c[-1] / e50 - 1) * 100
    neden = []
    if UZAMA_E50 is not None and e50_uz > UZAMA_E50:
        neden.append(f"EMA50'den %{e50_uz:.0f} uzak")
    if UZAMA_BB is not None and bbw > UZAMA_BB:
        neden.append(f"BB %{bbw:.0f} geniş")
    if UZAMA_ARALIK is not None and aralik > UZAMA_ARALIK:
        neden.append(f"mumlar çok oynak (%{aralik:.1f})")
    return "; ".join(neden)


# Likidite bilgisi (10 Ara 2026, backtest/yuksek_mae.py): GİR'lerin dörtte birinde sinyal öncesi 30 dk ortalama
# dakika dolar hacmi ~750 $ altı. Backtest kayma/spread modellemez; ince hissede büyük emir fiyatı kendisi oynatır.
# ELEMEZ (1 yılda ince dilim de artı) — sadece "pozisyonu en fazla ~1 dakikalık hacim kadar tut" uyarısı.
LIKIDITE_MUM = 30
LIKIDITE_POZ_KAT = 1.0      # önerilen en büyük pozisyon = kat × dakika dolar hacmi
LIKIDITE_INCE = 1500.0      # bunun altı "ince" (GİR'lerin ~yarısı)


def dk_dolar(c, v) -> float | None:
    """Sinyal mumundan (son mum) önceki 30 mumun ort. hacmi × sinyal kapanışı ($/dk). Yetersiz mum → None."""
    c, v = np.asarray(c, float), np.asarray(v, float)
    if len(c) < LIKIDITE_MUM + 1:
        return None
    return float(v[-LIKIDITE_MUM - 1:-1].mean() * c[-1])


def oncelik(gs) -> tuple[bool | None, list[str]]:
    """(güçlü mü, zayıflık nedenleri). ATR bilinmiyorsa (None, [])."""
    if ONCELIK_ATR is not None and gs.atr_y is None:
        return None, []
    neden = []
    if ONCELIK_SAAT is not None:
        t = datetime.fromtimestamp(gs.al_dk * 60, NY)
        if (t.hour, t.minute) < ONCELIK_SAAT:
            neden.append(f"sinyal {t:%H:%M} < {ONCELIK_SAAT[0]}:{ONCELIK_SAAT[1]:02d}")
    if ONCELIK_ATR is not None and gs.atr_y < ONCELIK_ATR:
        neden.append(f"ATR %{gs.atr_y:.1f} < %{ONCELIK_ATR:g} (hisse çok sakin)")
    return not neden, neden


def kirmizi_orani(dks, o, c, al_dk: int, bitis_dk: int) -> float | None:
    """al_dk < dakika < bitis_dk arasındaki (sinyal ve dolum mumları hariç) mumlarda kırmızı (kapanış < açılış) oranı."""
    m = (dks > al_dk) & (dks < bitis_dk)
    if not m.any():
        return None
    return float((c[m] < o[m]).mean())


def alma_nedeni(gs, kirmizi: float | None, dolum_var: bool) -> str | None:
    """Sinyal sonrası seçim. None = alınabilir. Kırmızı oranı sadece dolum olduysa karar verir."""
    if FILTRE_GUN_MAX is not None and gs.gun_degisim is not None and gs.gun_degisim > FILTRE_GUN_MAX:
        return f"sinyalde gün {gs.gun_degisim:+.0f}% > %{FILTRE_GUN_MAX:g}"
    if FILTRE_SAAT is not None:
        t = datetime.fromtimestamp(gs.al_dk * 60, NY)
        if (t.hour, t.minute) < FILTRE_SAAT:
            return f"sinyal {t:%H:%M} — {FILTRE_SAAT[0]}:{FILTRE_SAAT[1]:02d}'dan önce (sabah sinyalleri testte zararda)"
    if dolum_var and FILTRE_KIRMIZI_MAX is not None:
        if kirmizi is None:
            return "geri çekilme tek mumda geldi (sert düşüş)"
        if kirmizi > FILTRE_KIRMIZI_MAX:
            return f"sert geri çekilme: mumların %{kirmizi * 100:.0f}'i kırmızı (> %{FILTRE_KIRMIZI_MAX * 100:.0f})"
    return None


def degerlendir(gs, dks, o, h, l, c, seans_son_dk: int | None = None, simdi_dk: int | None = None) -> str | None:
    """geri_al.degerlendir'in yarı-yarı çıkışlı hâli. Değişen yeni durumu döner (yoksa None).

    seans_son_dk verilirse (16:00 NY, Pine ve kağıt hesapla aynı) sadece ondan ÖNCEKİ mumlara bakılır; seans
    bitince açık pozisyon "seans" olur (son seans mumunun kapanışından çıkış, cikis_fiyat), dolmamış emir "yok".
    simdi_dk: şu anki dakika (mum gelmeyen sığ hissede seansın bittiğini anlamak için)."""
    if gs.durum in ("hedef", "stop", "yok", "seans"):
        return None
    eski = gs.durum
    bitti = False
    if seans_son_dk is not None:
        son = max(int(dks[-1]) if len(dks) else 0, simdi_dk or 0)
        bitti = son >= seans_son_dk
        m = dks < seans_son_dk
        dks, o, h, l, c = dks[m], o[m], h[m], l[m], c[m]
    _ilerlet(gs, dks, o, h, l, c)
    if bitti and gs.durum == "bekliyor":
        gs.durum = "yok"
    elif bitti and gs.durum in ("al", "yarim") and len(c):
        gs.durum, gs.sonuc_dk, gs.cikis_fiyat = "seans", int(dks[-1]), float(c[-1])
    return gs.durum if gs.durum != eski else None


def _ilerlet(gs, dks, o, h, l, c) -> None:
    if gs.durum == "bekliyor":
        G.degerlendir(gs, dks, o, h, l, c)            # dolum mantığı aynı; hedefi aşağıda biz değerlendiririz
        if gs.durum in ("hedef", "stop") and gs.dolum_dk is not None:
            gs.durum, gs.sonuc_dk = "al", None
    if gs.durum in ("al", "yarim") and gs.dolum_dk is not None:
        m = dks >= gs.dolum_dk
        d, h2, c2 = dks[m], h[m], c[m]
        h1, hh2, st = (gs.dolum_fiyat * (1 + HEDEF1 / 100), gs.dolum_fiyat * (1 + HEDEF2 / 100),
                       gs.dolum_fiyat * (1 - G.STOP / 100))
        durum, yari_dk, sonuc = "al", None, None
        for k in range(len(d)):
            if k > 0 and durum == "al" and h2[k] >= h1:
                durum, yari_dk = "yarim", int(d[k])
            if k > 0 and durum == "yarim" and h2[k] >= hh2:
                durum, sonuc = "hedef", int(d[k])
                break
            if c2[k] < st:
                durum, sonuc = "stop", int(d[k])
                break
        gs.durum, gs.sonuc_dk = durum, sonuc
        gs.yari_dk = yari_dk if yari_dk is not None else gs.yari_dk


def _saat_dk(saat: tuple[int, int]) -> int:
    """04:00 NY'den dakika (gun_bas_dk 04:00 NY)."""
    return (saat[0] - 4) * 60 + saat[1]


def yuksek_sinyalleri(dks, o, h, l, c, v, g: S.Gostergeler, onceki: float, gun_bas_dk: int) -> list[int]:
    """Günün 'yüksek' sinyal mum indeksleri (en çok GUNLUK_MAX). gun_bas_dk: bugün 04:00 NY epoch dakika."""
    bas = int(np.searchsorted(dks, gun_bas_dk))
    if not onceki or len(c) - bas < 6:
        return []
    mid = S.sma(c, S.BB_LEN)
    with np.errstate(invalid="ignore", divide="ignore"):
        bbw = (g.bb_up - mid) * 2 / mid * 100
        atr_y = g.atr / c * 100
    vg, cg = v[bas:], c[bas:]
    vwap = np.full(len(c), np.nan)
    vwap[bas:] = np.cumsum(cg * vg) / np.maximum(np.cumsum(vg), 1e-9)
    hist = g.macd - g.macd_sig
    ilk = gun_bas_dk + (_saat_dk(SINYAL_SAAT) if SINYAL_SAAT else 0)
    son = gun_bas_dk + _saat_dk(SINYAL_SON)
    adaylar = [i for i, _ in S.al_sinyalleri(c, g)] if TETIK_SART else range(len(c))
    out = []
    for i in adaylar:
        if i < bas or i < 31 or not ilk <= dks[i] < son:
            continue
        gun = (c[i] / onceki - 1) * 100
        kosul = (GUN_MIN <= gun <= GUN_MAX
                 and (c[i] / c[i - 5] - 1) * 100 >= MOM_MIN
                 and hist[i] > 0 and hist[i] > hist[i - 1]
                 and c[i] > vwap[i]
                 and (not HACIM_SART or v[i] >= HACIM_KAT * v[i - 30:i].mean())
                 and bbw[i] >= BBW_MIN
                 and (ATR_MIN is None or atr_y[i] >= ATR_MIN))
        if kosul:
            out.append(i)
            if len(out) >= GUNLUK_MAX:
                break
    return out
