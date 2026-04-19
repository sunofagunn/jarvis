# tests/control/test_core_safe_mode.py
from jarvis.control import ControlPlane
from jarvis.control.adapters.fake import FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser
from jarvis.control.models import UIElement, Rect
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence

def _runtime(tmp):
    return VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )

def test_safe_mode_click_is_dry_run(tmp_path):
    ax = FakeAX()
    target = UIElement(role="AXButton", app="X", title="Send",
                       frame=Rect(x=0, y=0, w=10, h=10), source="ax")
    ax.add_element(target)
    rt = _runtime(tmp_path)
    cp = ControlPlane(verifier=rt, ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=True)
    r = cp.click(target)
    assert r.ok and r.simulated is True
    assert ax.calls == [], "AX must not be called in safe_mode"
    rows = rt.replay.recent(5)
    assert rows and rows[0].approval == "dry_run"

def test_safe_mode_read_ui_still_works(tmp_path):
    ax = FakeAX()
    cp = ControlPlane(verifier=_runtime(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=True)
    tree = cp.read_ui()
    assert tree.root.role == "AXApplication"

def test_safe_mode_screenshot_not_wrapped(tmp_path):
    ax = FakeAX()
    cp = ControlPlane(verifier=_runtime(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=True)
    b = cp.screenshot()
    assert b == b"FAKESCREEN"
    assert ax.calls and ax.calls[0][0] == "screenshot"
