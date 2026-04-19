# tests/hud/test_acceptance.py
import time, json
from starlette.testclient import TestClient
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import EscalationBus, VerifierRuntime, ReplayLog, Presence
from jarvis.verifier.models import ApprovalRequest
from jarvis.hud import HudBridge, build_app, WsConnections

def _stack(tmp):
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    rt = VerifierRuntime(replay=ReplayLog(tmp / "r"), bus=bus,
                         presence=Presence(is_afk_override=False),
                         mode_provider=lambda: mem.short.get_kv("mode") or "confirm-everything")
    conns = WsConnections()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=conns.broadcast_event)
    bridge.attach()
    app = build_app(bridge, conns)
    return mem, bus, app

def test_hello_under_200ms(tmp_path):
    mem, bus, app = _stack(tmp_path)
    client = TestClient(app)
    t0 = time.perf_counter()
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        dt = (time.perf_counter() - t0) * 1000
    assert hello["type"] == "hello"
    assert dt < 200, f"{dt:.0f}ms"
    mem.close()

def test_prompt_runs_orchestrator_and_emits_events(tmp_path):
    mem, bus, app = _stack(tmp_path)

    class FakeOrch:
        def handle(self, text, *, task_id=None):
            from jarvis.orchestrator.agent import AgentResult
            return AgentResult(ok=True, output="done: " + text)

    # re-wire bridge with orchestrator
    from jarvis.hud import HudBridge, WsConnections, build_app
    bus2 = EscalationBus()
    rt = VerifierRuntime(replay=ReplayLog(tmp_path / "r2"), bus=bus2,
                         presence=Presence(is_afk_override=False))
    conns = WsConnections()
    bridge = HudBridge(bus=bus2, memory=mem, verifier=rt,
                       orchestrator=FakeOrch(), emit=conns.broadcast_event)
    bridge.attach()
    app2 = build_app(bridge, conns)
    client = TestClient(app2)
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        ws.send_json({"type":"prompt","text":"hello"})
        started = ws.receive_json()
        ended = ws.receive_json()
    assert started["type"] == "task_started"
    assert ended["type"] == "task_ended" and ended["ok"] is True
    mem.close()

def test_round_trip_approve_under_100ms(tmp_path):
    mem, bus, app = _stack(tmp_path)
    client = TestClient(app)
    import threading
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        req = ApprovalRequest(tool="x", input={}, risky=True)
        res: dict = {}
        def waiter(): res["ok"] = bus.wait_for_approval(req, timeout=1.0)
        t = threading.Thread(target=waiter); t.start()
        evt = ws.receive_json()
        t0 = time.perf_counter()
        ws.send_json({"type":"approve","id":req.id,"approved":True})
        t.join(1.0)
        dt = (time.perf_counter() - t0) * 1000
    assert res.get("ok") is True
    assert dt < 100, f"{dt:.0f}ms"
    mem.close()
