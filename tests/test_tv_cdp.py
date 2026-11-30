"""tv_cdp.evaluate: CDP'nin beklenmeyen yanıtları TVError olmalı (30 Kas 2026: TradingView açılırken gelen
'result'suz yanıt KeyError ile takipçiyi düşürdü)."""
import json

import pytest

from sistem import tv_cdp


class _WS:
    def __init__(self, yanit: dict):
        self._y = json.dumps(yanit)

    def send(self, _m: str) -> None:
        pass

    def recv(self) -> str:
        return self._y

    def close(self) -> None:
        pass


@pytest.fixture
def ws_yanit(monkeypatch):
    def kur(yanit: dict) -> None:
        monkeypatch.setattr(tv_cdp, "page_ws_url", lambda port=9222: "ws://x")
        monkeypatch.setattr(tv_cdp.websocket, "create_connection", lambda *a, **k: _WS(yanit))
    return kur


def test_normal_yanit_cozulur(ws_yanit):
    ws_yanit({"id": 1, "result": {"result": {"type": "string", "value": '{"a": 1}'}}})
    assert tv_cdp.evaluate("x") == {"a": 1}


def test_cdp_hata_yaniti_tverror(ws_yanit):
    ws_yanit({"id": 1, "error": {"code": -32000, "message": "Execution context was destroyed."}})
    with pytest.raises(tv_cdp.TVError, match="context"):
        tv_cdp.evaluate("x")


def test_degersiz_yanit_tverror(ws_yanit):
    ws_yanit({"id": 1, "result": {"result": {"type": "undefined"}}})
    with pytest.raises(tv_cdp.TVError):
        tv_cdp.evaluate("x")
