"""ERKEN SİNYAL (13 Ara 2026): 'yüksek' kuralının (sistem/yuksek.py = Pine yüksek) bulduğu HER ilk sinyal — saat / gün
filtresine takılsa da — sitede listelenir ve Telegram'a gider. GİR kuralı değişmez; bu liste bilgi amaçlıdır.

1 yıl testi (backtest/yuksek_vs_2): 11:30 öncesi / gün > %20 sinyallerinde almak zararda; mesajda bu yazılır."""
from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
TR = ZoneInfo("Europe/Istanbul")
TAZE_DK = 5          # sinyal mumundan bu kadar dakika sonrasına kadar Telegram'a gider (yeniden başlatmada eski gitmesin)


@dataclass
class ErkenSinyal:
    sym: str
    ad: str
    al_dk: int           # sinyal mumu (epoch dakika)
    fiyat: float         # sinyal mumu kapanışı
    gun: float           # sinyalde gün değişimi %
    seviye: float        # −%5 geri çekilme alış seviyesi
    filtre: str          # "" = GİR adayı (geri çekilme beklenir); dolu = neden GİR olamaz
    eklendi: float       # görüldüğü an (epoch sn)


def _f(x: float) -> str:
    return f"{x:.2f}" if x >= 10 else f"{x:.3f}" if x >= 1 else f"{x:.4f}"


def saat_yazi(al_dk: int) -> str:
    t = datetime.fromtimestamp(al_dk * 60, NY)
    return f"{t:%H:%M} NY ({t.astimezone(TR):%H:%M} TR)"


def taze(x: ErkenSinyal, simdi_dk: int) -> bool:
    return simdi_dk - x.al_dk <= TAZE_DK


def mesaj(x: ErkenSinyal) -> str:
    sym = html.escape(x.sym.split(":")[-1])
    if x.filtre:
        durum = (f"⚪ GİR olamaz — {html.escape(x.filtre)}\n"
                 f"<i>Sadece bilgi: bu tür sinyallerde almak 1 yıl testinde zararda.</i>")
    else:
        durum = f"🟡 GİR adayı — 30 dk içinde {_f(x.seviye)} (−%5) geri çekilme beklenir; gelirse ayrıca GİR mesajı gelir"
    return (f"⚡ <b>YÜKSEK SİNYALİ: {sym}</b> {html.escape(x.ad)[:40]}\n"
            f"{saat_yazi(x.al_dk)} · fiyat <b>{_f(x.fiyat)}</b> · gün {x.gun:+.1f}%\n{durum}")
