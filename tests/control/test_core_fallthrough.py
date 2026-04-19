# tests/control/test_core_fallthrough.py
import pytest
from jarvis.control import ControlPlane
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeOmniUnavailable, FakeBrowser,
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

def _target():
    return UIElement(role="AXButton", app="X", title="Send",
                     frame=Rect(x=0, y=0, w=10, h=10), source="ax")

def test_live_click_hits_ax_first(tmp_path):
    ax = FakeAX(); ax.add_element(_target())
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.click(_target())
    assert r.ok and r.source == "ax"
    # exactly one call to AX.click
    assert sum(1 for k, _ in ax.calls if k == "click") == 1

def test_live_click_falls_to_applescript_when_ax_miss(tmp_path):
    ax = FakeAX()  # empty — find() returns None; but we're passing explicit target.
    # Force the fall-through by using an adapter whose click returns ok=False
    class AxFail(FakeAX):
        def click(self, el, *, button="left"):
            self.calls.append(("click", {"fail": True}))
            from jarvis.control.models import ActionResult
            return ActionResult(ok=False, source="ax", reason="not reachable")
    ax_fail = AxFail(); ax_fail.add_element(_target())
    osa = FakeAppleScript()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax_fail, osa=osa,
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.click(_target())
    assert r.ok and r.source == "applescript"
    assert len(osa.scripts) == 1

def test_live_click_falls_to_omni_when_ax_and_osa_fail(tmp_path):
    class AxFail(FakeAX):
        def click(self, el, *, button="left"):
            from jarvis.control.models import ActionResult
            return ActionResult(ok=False, source="ax", reason="x")
    ax_fail = AxFail(); ax_fail.add_element(_target())
    osa_fail = FakeAppleScript(fail=True)
    omni = FakeOmniParser(detections=[
        {"label": "Send", "box": Rect(x=100, y=100, w=50, h=30), "confidence": 0.9},
    ])
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax_fail, osa=osa_fail,
                      omni=omni, browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.click(_target())
    assert r.ok and r.source == "omni"
    assert omni.calls == 1

def test_live_click_fails_when_all_layers_down(tmp_path):
    class AxFail(FakeAX):
        def click(self, el, *, button="left"):
            from jarvis.control.models import ActionResult
            return ActionResult(ok=False, source="ax", reason="x")
    ax_fail = AxFail(); ax_fail.add_element(_target())
    osa_fail = FakeAppleScript(fail=True)
    omni_down = FakeOmniUnavailable()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax_fail, osa=osa_fail,
                      omni=omni_down, browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.click(_target())
    assert r.ok is False
    assert "layers" in (r.reason or "").lower() or "all" in (r.reason or "").lower()

def test_live_type_hits_ax(tmp_path):
    ax = FakeAX()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.type_text("hello")
    assert r.ok and any(k == "type" for k, _ in ax.calls)

def test_live_press_hits_ax(tmp_path):
    ax = FakeAX()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=FakeBrowser(),
                      safe_mode=False)
    r = cp.press(["cmd", "c"])
    assert r.ok and any(k == "press" for k, _ in ax.calls)
