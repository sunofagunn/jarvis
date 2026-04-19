# tests/control/test_ax_adapter.py
import os, pytest
from jarvis.control.adapters.ax import RealAX, AXEngine
from jarvis.control.models import ActionResult, Rect, UIElement


class FakeEngine:
    """Minimal AXEngine double. Records calls; returns canned data."""
    def __init__(self, *, ui_elements=None, screenshot=b"SCREEN"):
        self._elements = ui_elements or []
        self._screenshot = screenshot
        self.calls: list[tuple[str, dict]] = []

    def tree_for_frontmost(self, app=None):
        self.calls.append(("tree", {"app": app}))
        return self._elements

    def find_by_query(self, query, app=None):
        self.calls.append(("find", {"query": query, "app": app}))
        q = query.lower()
        for e in self._elements:
            if e.title and q in e.title.lower():
                return e
        return None

    def click(self, el, button):
        self.calls.append(("click", {"title": el.title, "button": button}))
        return True

    def type_text(self, text, into):
        self.calls.append(("type", {"text": text, "into": getattr(into, "title", None)}))
        return True

    def press(self, keys):
        self.calls.append(("press", {"keys": keys}))
        return True

    def scroll(self, dy, dx, at):
        self.calls.append(("scroll", {"dx": dx, "dy": dy}))
        return True

    def focus_window(self, app, title_substr):
        self.calls.append(("focus", {"app": app, "title": title_substr}))
        return True

    def open_app(self, name):
        self.calls.append(("open_app", {"name": name}))
        return True

    def screenshot(self, region):
        self.calls.append(("screenshot", {"region": region.model_dump() if region else None}))
        return self._screenshot


def _el(title="Send"):
    return UIElement(role="AXButton", app="Mail", title=title,
                     frame=Rect(x=0, y=0, w=50, h=20), source="ax")


def test_tree_returns_ui_tree():
    eng = FakeEngine(ui_elements=[_el()])
    ax = RealAX(engine=eng)
    tree = ax.tree()
    assert tree.root.role == "AXApplication"
    assert any(n.title == "Send" for n in tree.nodes)
    assert ("tree", {"app": None}) in eng.calls

def test_find_hit_and_miss():
    eng = FakeEngine(ui_elements=[_el("Send")])
    ax = RealAX(engine=eng)
    hit = ax.find("send")
    assert hit and hit.title == "Send"
    miss = ax.find("Nope")
    assert miss is None

def test_click_success_returns_action_result():
    eng = FakeEngine()
    ax = RealAX(engine=eng)
    r = ax.click(_el())
    assert r.ok is True and r.source == "ax"
    assert any(k == "click" for k, _ in eng.calls)

def test_click_engine_failure_surfaces():
    class BadEngine(FakeEngine):
        def click(self, el, button): raise RuntimeError("AX permission denied")
    ax = RealAX(engine=BadEngine())
    r = ax.click(_el())
    assert r.ok is False
    assert "permission" in (r.reason or "").lower()

def test_type_and_press_success():
    eng = FakeEngine()
    ax = RealAX(engine=eng)
    assert ax.type_text("hello").ok
    assert ax.press(["cmd","c"]).ok
    kinds = [k for k,_ in eng.calls]
    assert "type" in kinds and "press" in kinds

def test_scroll_and_focus_and_open_app():
    eng = FakeEngine()
    ax = RealAX(engine=eng)
    assert ax.scroll(100).ok
    assert ax.focus_window("Safari").ok
    assert ax.open_app("Mail").ok

def test_screenshot_returns_bytes_and_supports_region():
    eng = FakeEngine(screenshot=b"PNG!")
    ax = RealAX(engine=eng)
    full = ax.screenshot()
    assert full == b"PNG!"
    partial = ax.screenshot(region=Rect(x=0,y=0,w=10,h=10))
    assert partial == b"PNG!"
    # both screenshot() calls recorded; the second had region
    regions = [r for k,r in eng.calls if k == "screenshot"]
    assert len(regions) == 2

def test_default_engine_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    ax = RealAX()  # no engine, no JARVIS_LIVE
    with pytest.raises(NotImplementedError) as exc:
        ax.tree()
    assert "JARVIS_LIVE" in str(exc.value)

def test_default_engine_gated_without_pyobjc(monkeypatch):
    """With JARVIS_LIVE=1 but pyobjc unavailable, raise helpful NotImplementedError."""
    monkeypatch.setenv("JARVIS_LIVE", "1")
    ax = RealAX(_pyobjc_available=False)
    with pytest.raises(NotImplementedError) as exc:
        ax.tree()
    assert "pyobjc" in str(exc.value).lower() or "macos" in str(exc.value).lower()

@pytest.mark.live
def test_live_smoke_tree_has_frontmost_app():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import ApplicationServices  # noqa: F401
    except ImportError:
        pytest.skip("pyobjc-framework-ApplicationServices not installed")
    ax = RealAX()
    tree = ax.tree()
    assert tree.root.role == "AXApplication"
    assert tree.root.app  # frontmost app name populated
