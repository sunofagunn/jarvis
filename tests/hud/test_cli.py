# tests/hud/test_cli.py
import io
from jarvis.hud.cli import HeadlessClient
from jarvis.hud.bridge import HudBridge
from jarvis.hud.protocol import Hello, ApprovalRequestEvt, SafeModeChangedEvt
from jarvis.verifier import EscalationBus, VerifierRuntime, ReplayLog, Presence
from jarvis.verifier.models import ApprovalRequest

def _bridge(tmp):
    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    rt = VerifierRuntime(replay=ReplayLog(tmp / "r"), bus=bus,
                         presence=Presence(is_afk_override=False))
    cli = HeadlessClient()
    bridge = HudBridge(bus=bus, memory=mem, verifier=rt, emit=cli.emit)
    bridge.attach()
    return mem, bus, bridge, cli

def test_headless_renders_approval(tmp_path):
    mem, bus, bridge, cli = _bridge(tmp_path)
    bus.publish_approval(ApprovalRequest(tool="control.click", input={"x":1}, risky=True))
    out = cli.render_recent()
    assert "approval_request" in out and "control.click" in out
    mem.close()

def test_headless_forwards_input_to_bridge(tmp_path):
    mem, bus, bridge, cli = _bridge(tmp_path)
    import json
    bridge.handle_command(json.dumps({"type":"set_safe_mode","safe_mode":False}))
    out = cli.render_recent()
    assert "safe_mode_changed" in out
    mem.close()
