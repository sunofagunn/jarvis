# tests/control/test_fakes.py
from jarvis.control.adapters.fake import (
    FakeAX, FakeAppleScript, FakeOmniParser, FakeBrowser,
    FakeOmniUnavailable,
)
from jarvis.control.models import BrowserCommand, Rect, UIElement

def test_fake_ax_find_hit_then_click():
    ax = FakeAX()
    ax.add_element(UIElement(role="AXButton", app="X", title="Send",
                             frame=Rect(x=0, y=0, w=10, h=10), source="ax"))
    el = ax.find("Send")
    assert el and el.title == "Send"
    r = ax.click(el)
    assert r.ok and r.source == "ax"

def test_fake_ax_find_miss():
    ax = FakeAX()
    assert ax.find("anything") is None

def test_fake_applescript_script_and_err():
    osa = FakeAppleScript(result={"ok": True})
    assert osa.run_script("tell application ...").ok

    osa_err = FakeAppleScript(fail=True)
    assert osa_err.run_script("tell ...").ok is False

def test_fake_omniparser_detect():
    omni = FakeOmniParser(detections=[
        {"label": "Send", "box": Rect(x=100, y=100, w=50, h=30), "confidence": 0.9}
    ])
    dets = omni.detect(b"screenshot")
    assert len(dets) == 1 and dets[0].label == "Send"

def test_fake_omniparser_unavailable():
    omni = FakeOmniUnavailable()
    import pytest
    from jarvis.control.adapters.base import OmniParserUnavailable
    with pytest.raises(OmniParserUnavailable):
        omni.detect(b"x")

def test_fake_browser_navigate_and_click():
    br = FakeBrowser()
    r = br.run(BrowserCommand(kind="navigate", arg="https://x"))
    assert r.ok and br.history[-1] == ("navigate", "https://x")
    r2 = br.run(BrowserCommand(kind="click", selector="#go"))
    assert r2.ok and br.history[-1] == ("click", "#go")
