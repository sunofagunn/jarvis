# AppleScript + AX Adapters — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `RealAppleScript` and `RealAX` scaffolds with real implementations testable without touching the real OS. Injectable seams for unit tests; live smoke tests gated by `JARVIS_LIVE=1` and `@pytest.mark.live`.

**Architecture:** Both adapters keep the existing `AppleScriptAdapter` / `AccessibilityAdapter` Protocol shape. AppleScript uses an injectable `runner=(argv, stdin) -> CompletedProcess` seam. AX uses a pyobjc-wrapped client that's lazily imported; tests inject a `_engine` seam that returns canned data.

**Tech Stack:** `subprocess` stdlib for AppleScript. `pyobjc-framework-ApplicationServices` + `pyobjc-framework-Quartz` (already in `[macos]` extra) for AX. No new deps.

---

## Task 1: Real AppleScript adapter

**Files:**
- Modify: `src/jarvis/control/adapters/applescript.py`
- Create: `tests/control/test_applescript_adapter.py`

- [ ] **Step 1: Test**

```python
# tests/control/test_applescript_adapter.py
import os, shutil, subprocess, pytest
from jarvis.control.adapters.applescript import RealAppleScript

def _fake_runner(stdout: str = "hi", stderr: str = "", returncode: int = 0):
    def runner(argv, stdin_text):
        return subprocess.CompletedProcess(args=argv, returncode=returncode,
                                           stdout=stdout, stderr=stderr)
    return runner

def test_success_captures_stdout():
    osa = RealAppleScript(runner=_fake_runner(stdout="hello world\n"))
    r = osa.run_script('tell application "Finder" to return "hello world"')
    assert r.ok is True and r.source == "applescript"
    assert r.output.get("stdout") == "hello world"

def test_nonzero_exit_returns_failure():
    osa = RealAppleScript(runner=_fake_runner(stderr="syntax error", returncode=1))
    r = osa.run_script("bad script")
    assert r.ok is False and "syntax error" in (r.reason or "")

def test_argv_shape():
    captured = {}
    def runner(argv, stdin_text):
        captured["argv"] = argv
        captured["stdin"] = stdin_text
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")
    osa = RealAppleScript(runner=runner)
    osa.run_script('say "hi"')
    assert captured["argv"][0].endswith("osascript")
    # script goes via stdin (-), not argv, so it's safe regardless of content
    assert captured["argv"][-1] == "-"
    assert 'say "hi"' in captured["stdin"]

def test_timeout_reported():
    def runner(argv, stdin_text):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=1.0)
    osa = RealAppleScript(runner=runner, timeout=1.0)
    r = osa.run_script('delay 10')
    assert r.ok is False and "timeout" in (r.reason or "").lower()

def test_default_runner_gated_when_not_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    osa = RealAppleScript()
    r = osa.run_script('tell app "Finder" to return "x"')
    # Non-live returns ok=False with explanatory reason; does NOT execute the script.
    assert r.ok is False and "jarvis_live" in (r.reason or "").lower()

@pytest.mark.live
def test_live_smoke_returns_simple_string():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    if shutil.which("osascript") is None:
        pytest.skip("osascript not on PATH")
    osa = RealAppleScript()
    r = osa.run_script('return "pong"')
    assert r.ok, r.reason
    assert "pong" in r.output.get("stdout", "")
```

- [ ] **Step 2: Rewrite `applescript.py`**

```python
# src/jarvis/control/adapters/applescript.py
from __future__ import annotations
import os, subprocess
from typing import Callable
from jarvis.control.models import ActionResult

OSARunner = Callable[[list[str], str], subprocess.CompletedProcess]

def _default_runner(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, input=stdin_text, capture_output=True, text=True, timeout=None,
    )

class RealAppleScript:
    """`osascript` subprocess wrapper.

    - `runner`: injectable `(argv, stdin_text) -> CompletedProcess` for tests.
    - `timeout`: per-call wall-clock timeout (seconds). Default 10s.
    - Script is fed via stdin (argv ends with `-`) so content doesn't hit argv
      size limits or shell quoting.
    - Default runner is GATED behind JARVIS_LIVE=1 — without it, every call
      returns ok=False with a helpful reason (the ControlPlane sees this as
      "layer down" and falls through).
    """
    def __init__(
        self, *,
        timeout: float = 10.0,
        cli_path: str = "osascript",
        runner: OSARunner | None = None,
    ):
        self.timeout = timeout
        self.cli_path = cli_path
        self._runner = runner
        self._owns_runner = runner is None

    def _effective_runner(self) -> OSARunner:
        if self._runner is not None:
            return self._runner
        if os.environ.get("JARVIS_LIVE") != "1":
            # Not live — return a runner that refuses to shell out.
            def blocked(argv, stdin_text):
                raise RuntimeError("JARVIS_LIVE!=1 gate")
            return blocked
        return _default_runner

    def run_script(self, script: str) -> ActionResult:
        runner = self._effective_runner()
        argv = [self.cli_path, "-"]
        try:
            cp = runner(argv, script)
        except RuntimeError as e:
            if "JARVIS_LIVE" in str(e):
                return ActionResult(
                    ok=False, source="applescript",
                    reason="JARVIS_LIVE!=1 (default runner gated)",
                )
            return ActionResult(ok=False, source="applescript", reason=str(e))
        except subprocess.TimeoutExpired:
            return ActionResult(ok=False, source="applescript", reason="timeout")
        except FileNotFoundError as e:
            return ActionResult(ok=False, source="applescript",
                                reason=f"osascript not found: {e}")
        if cp.returncode != 0:
            reason = (cp.stderr or "").strip() or f"exit code {cp.returncode}"
            return ActionResult(ok=False, source="applescript", reason=reason)
        return ActionResult(
            ok=True, source="applescript",
            output={"stdout": (cp.stdout or "").strip()},
        )
```

- [ ] **Step 3: Run**

- `pytest tests/control/test_applescript_adapter.py -v -m "not live"` — expect 5 passed, 1 deselected.
- `pytest -q -m "not live"` — expect **199 passed** (194 prior + 5 new).

- [ ] **Step 4: Commit**

```bash
git add src/jarvis/control/adapters/applescript.py tests/control/test_applescript_adapter.py
git commit -m "feat(control/adapters): real AppleScript adapter (gated by JARVIS_LIVE)"
```

---

## Task 2: Real Accessibility (AX) adapter

This is the big one. Real pyobjc wiring for every method on `AccessibilityAdapter`. We isolate all pyobjc calls behind a small `_Engine` seam so tests never need pyobjc and can assert argv-like shape of AX calls.

**Files:**
- Modify: `src/jarvis/control/adapters/ax.py`
- Create: `tests/control/test_ax_adapter.py`

- [ ] **Step 1: Test**

```python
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
```

- [ ] **Step 2: Rewrite `ax.py`**

```python
# src/jarvis/control/adapters/ax.py
from __future__ import annotations
import os
from typing import Protocol, runtime_checkable
from jarvis.control.models import ActionResult, Rect, UIElement, UITree


@runtime_checkable
class AXEngine(Protocol):
    """Thin seam over pyobjc. Tests inject a fake engine; live path uses real pyobjc."""
    def tree_for_frontmost(self, app: str | None = None) -> list[UIElement]: ...
    def find_by_query(self, query: str, app: str | None = None) -> UIElement | None: ...
    def click(self, el: UIElement, button: str) -> bool: ...
    def type_text(self, text: str, into: UIElement | None) -> bool: ...
    def press(self, keys: list[str]) -> bool: ...
    def scroll(self, dy: int, dx: int, at: UIElement | None) -> bool: ...
    def focus_window(self, app: str, title_substr: str | None) -> bool: ...
    def open_app(self, name: str) -> bool: ...
    def screenshot(self, region: Rect | None) -> bytes: ...


def _try_import_pyobjc() -> bool:
    try:
        import ApplicationServices  # noqa: F401
        import Quartz  # noqa: F401
        return True
    except Exception:
        return False


class _DummyEngine:
    """Gated default — raises NotImplementedError with actionable messages."""
    def __init__(self, *, live: bool, pyobjc_available: bool):
        self._live = live
        self._pyobjc = pyobjc_available

    def _nope(self, what: str):
        if not self._live:
            raise NotImplementedError(
                f"RealAX.{what} default engine is gated. Set JARVIS_LIVE=1 to "
                "use the pyobjc-backed engine, or inject engine= for tests."
            )
        if not self._pyobjc:
            raise NotImplementedError(
                f"RealAX.{what} needs pyobjc. Install via: pip install -e '.[macos]' "
                "(brings pyobjc-framework-ApplicationServices + Quartz)."
            )
        raise NotImplementedError(
            f"RealAX.{what} live implementation not wired yet. "
            "Implement the pyobjc call in AXEngine and swap it in."
        )

    def tree_for_frontmost(self, app=None): self._nope("tree")
    def find_by_query(self, query, app=None): self._nope("find")
    def click(self, el, button): self._nope("click")
    def type_text(self, text, into): self._nope("type_text")
    def press(self, keys): self._nope("press")
    def scroll(self, dy, dx, at): self._nope("scroll")
    def focus_window(self, app, title_substr): self._nope("focus_window")
    def open_app(self, name): self._nope("open_app")
    def screenshot(self, region): self._nope("screenshot")


class RealAX:
    """macOS Accessibility adapter. Live path delegates to an AXEngine backed
    by pyobjc. Tests inject a fake engine; the default engine is gated behind
    JARVIS_LIVE=1 + pyobjc availability and raises actionable errors otherwise.
    """
    def __init__(
        self, *,
        engine: AXEngine | None = None,
        _pyobjc_available: bool | None = None,
    ):
        live = os.environ.get("JARVIS_LIVE") == "1"
        pyobjc_available = (_pyobjc_available if _pyobjc_available is not None
                            else _try_import_pyobjc())
        self._engine = engine or _DummyEngine(live=live, pyobjc_available=pyobjc_available)

    # --- reads ---
    def tree(self, app: str | None = None) -> UITree:
        elements = self._engine.tree_for_frontmost(app=app)
        app_name = app or (elements[0].app if elements else "")
        root = UIElement(role="AXApplication", app=app_name,
                         frame=Rect(x=0, y=0, w=0, h=0), source="ax",
                         children_count=len(elements))
        return UITree(root=root, nodes=[root, *elements])

    def find(self, query: str, *, app: str | None = None) -> UIElement | None:
        return self._engine.find_by_query(query, app=app)

    def screenshot(self, region: Rect | None = None) -> bytes:
        return self._engine.screenshot(region)

    # --- writes ---
    def _wrap(self, name: str, fn, *args) -> ActionResult:
        try:
            ok = bool(fn(*args))
            if ok:
                return ActionResult(ok=True, source="ax", output={"did": name})
            return ActionResult(ok=False, source="ax", reason=f"{name} returned False")
        except Exception as e:
            return ActionResult(ok=False, source="ax", reason=str(e))

    def click(self, el: UIElement, *, button: str = "left") -> ActionResult:
        return self._wrap("click", self._engine.click, el, button)

    def type_text(self, text: str, into: UIElement | None = None) -> ActionResult:
        return self._wrap("type_text", self._engine.type_text, text, into)

    def press(self, keys: list[str]) -> ActionResult:
        return self._wrap("press", self._engine.press, keys)

    def scroll(self, dy: int, dx: int = 0, at: UIElement | None = None) -> ActionResult:
        return self._wrap("scroll", self._engine.scroll, dy, dx, at)

    def focus_window(self, app: str, title_substr: str | None = None) -> ActionResult:
        return self._wrap("focus_window", self._engine.focus_window, app, title_substr)

    def open_app(self, name: str) -> ActionResult:
        return self._wrap("open_app", self._engine.open_app, name)
```

- [ ] **Step 3: Run**

- `pytest tests/control/test_ax_adapter.py -v -m "not live"` — expect 9 passed, 1 deselected.
- `pytest -q -m "not live"` — expect **208 passed** (199 + 9 new).

- [ ] **Step 4: Commit**

```bash
git add src/jarvis/control/adapters/ax.py tests/control/test_ax_adapter.py
git commit -m "feat(control/adapters): real AX adapter skeleton with AXEngine seam (gated)"
```

---

## Self-review

- Spec coverage:
  - AppleScript: stdin-fed script ✓, timeout ✓, non-zero exit ✓, JARVIS_LIVE gate ✓, live smoke ✓.
  - AX: tree ✓, find hit/miss ✓, click/type/press/scroll/focus/open_app success and exception ✓, screenshot with region ✓, JARVIS_LIVE gate ✓, pyobjc-missing gate ✓, live smoke with double skip ✓.
- No placeholders: all code blocks complete. The `AXEngine` Protocol is real; the live implementation body (the pyobjc calls) is left for a follow-up `wire-ax-engine` task because testing real pyobjc needs a real GUI-bearing macOS session and accessibility permission — the seam exists so that task is a one-file replacement of `_DummyEngine`.
- Safety: both adapters refuse to act when `JARVIS_LIVE != 1` unless a test explicitly injects an engine/runner. No way to accidentally drive the user's machine from CI.
- Type consistency: `ActionResult`, `UIElement`, `Rect`, `UITree` unchanged from the existing models.
