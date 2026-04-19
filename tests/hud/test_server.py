# tests/hud/test_server.py
import asyncio, json
import pytest
from jarvis.hud.server import build_app, WsConnections
from jarvis.hud.bridge import HudBridge
from jarvis.verifier import EscalationBus, VerifierRuntime, ReplayLog, Presence
from starlette.testclient import TestClient

def _make(tmp):
    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    rt = VerifierRuntime(replay=ReplayLog(tmp / "r"), bus=bus,
                         presence=Presence(is_afk_override=False))
    conns = WsConnections()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=conns.broadcast_event)
    bridge.attach()
    app = build_app(bridge, conns)
    return mem, bus, app

def test_ws_hello_on_connect(tmp_path):
    mem, bus, app = _make(tmp_path)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
    mem.close()

def test_ws_receives_approval_then_approves(tmp_path):
    from jarvis.verifier.models import ApprovalRequest
    import threading
    mem, bus, app = _make(tmp_path)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        req = ApprovalRequest(tool="control.click", input={"x": 1}, risky=True)
        result: dict = {}
        def waiter():
            result["approved"] = bus.wait_for_approval(req, timeout=2.0)
        t = threading.Thread(target=waiter); t.start()
        evt = ws.receive_json()
        assert evt["type"] == "approval_request" and evt["id"] == req.id
        ws.send_json({"type":"approve","id":req.id,"approved":True})
        t.join(2.0)
        assert result.get("approved") is True
    mem.close()

def test_ws_set_safe_mode_and_echo(tmp_path):
    mem, bus, app = _make(tmp_path)
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type":"set_safe_mode","safe_mode":False})
        evt = ws.receive_json()
        assert evt["type"] == "safe_mode_changed" and evt["safe_mode"] is False
    assert mem.short.get_kv("safe_mode") == "false"
    mem.close()
