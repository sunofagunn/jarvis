# tests/control/test_core_browser.py
from jarvis.control import ControlPlane, BrowserCommand
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser,
)
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence

def _rt(tmp):
    return VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )

def test_browser_navigate_does_not_touch_ax(tmp_path):
    ax = FakeAX(); osa = FakeAppleScript(); omni = FakeOmniParser()
    br = FakeBrowser()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=ax, osa=osa, omni=omni, browser=br,
                      safe_mode=False)
    r = cp.browser_do(BrowserCommand(kind="navigate", arg="https://example.com"))
    assert r.ok and r.source == "browser"
    assert ax.calls == [] and osa.scripts == [] and omni.calls == 0
    assert br.history == [("navigate", "https://example.com")]

def test_browser_safe_mode_is_dry(tmp_path):
    br = FakeBrowser()
    cp = ControlPlane(verifier=_rt(tmp_path), ax=FakeAX(), osa=FakeAppleScript(),
                      omni=FakeOmniParser(), browser=br, safe_mode=True)
    r = cp.browser_do(BrowserCommand(kind="click", selector="#go"))
    assert r.ok and r.simulated is True
    assert br.history == []
