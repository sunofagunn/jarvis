# tests/hud/test_bridge_integration.py
import time
from jarvis.verifier import EscalationBus, ReplayLog, VerifierRuntime, Presence
from jarvis.verifier.models import VerifierEvent, ApprovalRequest
from jarvis.hud.bridge import HudBridge
from jarvis.hud.protocol import (
    ApprovalRequestEvt, AskHumanEvt, SafeModeChangedEvt, ModeChangedEvt,
    parse_event,
)

class _Capture:
    def __init__(self):
        self.out: list[str] = []
    def __call__(self, evt) -> None:
        self.out.append(evt.model_dump_json())

def _env(tmp):
    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    rt = VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: mem.short.get_kv("mode") or "confirm-everything",
    )
    return mem, bus, rt

def test_bridge_forwards_approval_request(tmp_path):
    mem, bus, rt = _env(tmp_path)
    cap = _Capture()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=cap)
    bridge.attach()
    bus.publish_approval(ApprovalRequest(tool="x", input={}, risky=True))
    time.sleep(0.05)
    msgs = [parse_event(s) for s in cap.out]
    assert any(isinstance(m, ApprovalRequestEvt) for m in msgs)
    mem.close()

def test_bridge_forwards_ask_human(tmp_path):
    mem, bus, rt = _env(tmp_path)
    cap = _Capture()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=cap)
    bridge.attach()
    bus.publish(VerifierEvent(kind="ask_human", message="stuck", payload={}))
    time.sleep(0.05)
    msgs = [parse_event(s) for s in cap.out]
    assert any(isinstance(m, AskHumanEvt) for m in msgs)
    mem.close()

def test_handle_approve_resolves_bus(tmp_path):
    mem, bus, rt = _env(tmp_path)
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=lambda e: None)
    bridge.attach()
    req = ApprovalRequest(tool="x", input={}, risky=True)
    import threading
    res: dict = {}
    def waiter():
        res["ok"] = bus.wait_for_approval(req, timeout=1.0)
    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    bridge.handle_command('{"type":"approve","id":"' + req.id + '","approved":true}')
    t.join(1.0)
    assert res.get("ok") is True
    mem.close()

def test_handle_reply_resolves_event(tmp_path):
    mem, bus, rt = _env(tmp_path)
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=lambda e: None)
    bridge.attach()
    ev = VerifierEvent(kind="ask_human", message="?", payload={})
    import threading
    res: dict = {}
    def waiter():
        res["reply"] = bus.wait_for_reply(ev.id, timeout=1.0)
    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    bridge.handle_command('{"type":"reply","id":"' + ev.id + '","payload":{"ok":true,"text":"go"}}')
    t.join(1.0)
    assert res["reply"] == {"ok": True, "text": "go"}
    mem.close()

def test_set_safe_mode_writes_kv_and_emits_event(tmp_path):
    mem, bus, rt = _env(tmp_path)
    cap = _Capture()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=cap)
    bridge.attach()
    bridge.handle_command('{"type":"set_safe_mode","safe_mode":false}')
    assert mem.short.get_kv("safe_mode") == "false"
    msgs = [parse_event(s) for s in cap.out]
    assert any(isinstance(m, SafeModeChangedEvt) and m.safe_mode is False for m in msgs)
    mem.close()

def test_set_mode_writes_kv_and_emits_event(tmp_path):
    mem, bus, rt = _env(tmp_path)
    cap = _Capture()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=cap)
    bridge.attach()
    bridge.handle_command('{"type":"set_mode","mode":"autonomous"}')
    assert mem.short.get_kv("mode") == "autonomous"
    msgs = [parse_event(s) for s in cap.out]
    assert any(isinstance(m, ModeChangedEvt) and m.mode == "autonomous" for m in msgs)
    mem.close()

def test_prompt_invokes_orchestrator(tmp_path):
    mem, bus, rt = _env(tmp_path)

    class FakeOrchestrator:
        def __init__(self):
            self.calls: list[str] = []
        def handle(self, prompt: str, *, task_id: str | None = None):
            self.calls.append(prompt)
            from jarvis.orchestrator.agent import AgentResult
            return AgentResult(ok=True, output="handled: " + prompt)

    orch = FakeOrchestrator()
    cap = _Capture()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt,
                       orchestrator=orch, emit=cap)
    bridge.attach()
    bridge.handle_command('{"type":"prompt","text":"hello world"}')
    # _run_prompt now runs on a background thread — wait briefly for events
    import time as _t
    for _ in range(20):
        types = [parse_event(s).type for s in cap.out]
        if "task_ended" in types:
            break
        _t.sleep(0.05)
    assert orch.calls == ["hello world"]
    types = [parse_event(s).type for s in cap.out]
    assert "task_started" in types and "task_ended" in types
    mem.close()
