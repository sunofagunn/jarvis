# tests/control/test_browser_adapter.py
import os, pytest
from jarvis.control.adapters.browser import RealBrowser, BrowserEngine
from jarvis.control.models import ActionResult, BrowserCommand


class _FakeEngine:
    def __init__(self, *, result: dict | None = None, fail: bool = False):
        self._result = result or {"ok": True, "output": "done"}
        self._fail = fail
        self.calls: list[dict] = []
    def dispatch(self, cmd: dict) -> dict:
        self.calls.append(cmd)
        if self._fail:
            raise RuntimeError("browser crashed")
        return self._result


def test_navigate_hits_engine():
    eng = _FakeEngine(result={"ok": True, "output": "loaded"})
    br = RealBrowser(engine=eng)
    r = br.run(BrowserCommand(kind="navigate", arg="https://example.com"))
    assert r.ok and r.source == "browser"
    assert eng.calls[0]["kind"] == "navigate" and eng.calls[0]["arg"] == "https://example.com"

def test_click_uses_selector():
    eng = _FakeEngine()
    br = RealBrowser(engine=eng)
    r = br.run(BrowserCommand(kind="click", selector="#go"))
    assert r.ok
    assert eng.calls[0]["selector"] == "#go"

def test_type_uses_text():
    eng = _FakeEngine()
    br = RealBrowser(engine=eng)
    br.run(BrowserCommand(kind="type", selector="#q", text="hello"))
    assert eng.calls[0]["text"] == "hello"

def test_engine_exception_becomes_action_result_failure():
    eng = _FakeEngine(fail=True)
    r = RealBrowser(engine=eng).run(BrowserCommand(kind="navigate", arg="x"))
    assert r.ok is False and "browser crashed" in (r.reason or "")

def test_default_engine_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    r = RealBrowser().run(BrowserCommand(kind="navigate", arg="https://x"))
    assert r.ok is False and "jarvis_live" in (r.reason or "").lower()

def test_default_engine_gated_without_browser_use(monkeypatch):
    monkeypatch.setenv("JARVIS_LIVE", "1")
    r = RealBrowser(_browser_use_available=False).run(
        BrowserCommand(kind="navigate", arg="https://x")
    )
    assert r.ok is False
    msg = (r.reason or "").lower()
    assert "browser-use" in msg or "browser_use" in msg or "[browser]" in msg

@pytest.mark.live
def test_live_smoke_browser():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import browser_use  # noqa: F401
    except ImportError:
        pytest.skip("browser-use not installed")
    pytest.skip("live browser smoke requires Playwright + real browser install")
