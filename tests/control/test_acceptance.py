# tests/control/test_acceptance.py
import time
from jarvis.control import ControlPlane, BrowserCommand
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser,
)
from jarvis.control.models import UIElement, Rect
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence

def _rt(tmp):
    return VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )

def test_safe_mode_default_never_touches_adapters(tmp_path):
    ax = FakeAX(); osa = FakeAppleScript(); omni = FakeOmniParser()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=osa, omni=omni,
                      browser=FakeBrowser())  # safe_mode=True default
    target = UIElement(role="AXButton", app="X", title="Send",
                       frame=Rect(x=0, y=0, w=10, h=10), source="ax")
    cp.click(target); cp.type_text("hi"); cp.press(["cmd","a"])
    cp.open_app("Safari"); cp.scroll(100)
    assert ax.calls == [] and osa.scripts == [] and omni.calls == 0

def test_live_mode_full_stack_writes_replay(tmp_path):
    ax = FakeAX()
    ax.add_element(UIElement(role="AXButton", app="X", title="Send",
                             frame=Rect(x=0,y=0,w=10,h=10), source="ax"))
    rt = _rt(tmp_path)
    cp = ControlPlane(verifier=rt, ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=False)
    cp.click(UIElement(role="AXButton", app="X", title="Send",
                       frame=Rect(x=0,y=0,w=10,h=10), source="ax"))
    cp.type_text("hello")
    rows = rt.replay.recent(5)
    tools = {r.tool for r in rows}
    assert "control.click" in tools and "control.type_text" in tools

def test_read_ui_perf_50_calls_under_500ms(tmp_path):
    ax = FakeAX()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser())
    t0 = time.perf_counter()
    for _ in range(50):
        cp.read_ui()
    dt = time.perf_counter() - t0
    assert dt < 0.5, f"{dt:.2f}s"
