# Control Plane Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship `jarvis.control`: a layered control plane (AX → AppleScript → OmniParser → Browser-Use) with a `safe_mode` dry-run default, every mutating action wrapped in the verifier.

**Architecture:** `ControlPlane` facade coordinating four adapters, each behind a small Protocol. Unit tests use fake adapters exclusively. Real adapters are scaffolded but call out to the OS only when `JARVIS_LIVE=1`.

**Tech Stack:** Python 3.11, reuses `jarvis.verifier` and (optionally) `jarvis.memory`. New deps: none required for test path; real adapters pull `pyobjc-framework-ApplicationServices` (macOS extra) lazily.

---

## File Structure

```
src/jarvis/control/__init__.py              # re-exports ControlPlane + Action types
src/jarvis/control/models.py                # UIElement, UITree, Rect, ActionResult, BrowserCommand
src/jarvis/control/adapters/__init__.py
src/jarvis/control/adapters/base.py         # Protocols: AccessibilityAdapter, AppleScriptAdapter, OmniParserAdapter, BrowserAdapter
src/jarvis/control/adapters/fake.py         # Fake* implementations used by tests + dry-run
src/jarvis/control/adapters/ax.py           # real AX adapter (stub body; imports pyobjc lazily)
src/jarvis/control/adapters/applescript.py  # subprocess osascript (stub body)
src/jarvis/control/adapters/omniparser.py   # lazy model load (stub body)
src/jarvis/control/adapters/browser.py      # Browser-Use wrapper (stub body)
src/jarvis/control/postcheck.py             # pixel_diff + structural postchecks
src/jarvis/control/core.py                  # ControlPlane facade
tests/control/__init__.py
tests/control/test_models.py
tests/control/test_postcheck.py
tests/control/test_fakes.py
tests/control/test_core_safe_mode.py
tests/control/test_core_fallthrough.py
tests/control/test_core_browser.py
tests/control/test_acceptance.py
```

---

## Task 1: Models

**Files:**
- Create: `src/jarvis/control/__init__.py` (empty for now)
- Create: `src/jarvis/control/models.py`
- Create: `tests/control/__init__.py` (empty)
- Create: `tests/control/test_models.py`

- [ ] **Step 1: Test**

```python
# tests/control/test_models.py
from jarvis.control.models import (
    Rect, UIElement, UITree, ActionResult, BrowserCommand,
)

def test_rect_center():
    r = Rect(x=10, y=20, w=30, h=40)
    assert r.center() == (25, 40)

def test_uielement_defaults():
    e = UIElement(role="AXButton", app="Safari",
                  frame=Rect(x=0, y=0, w=10, h=10), source="ax")
    assert e.title is None and e.children_count == 0 and e.path == []

def test_uitree_traversal():
    root = UIElement(role="AXApplication", app="Safari",
                     frame=Rect(x=0, y=0, w=1000, h=800), source="ax",
                     children_count=1)
    child = UIElement(role="AXWindow", app="Safari",
                      frame=Rect(x=0, y=0, w=1000, h=800), source="ax")
    tree = UITree(root=root, nodes=[root, child])
    assert len(tree.nodes) == 2

def test_action_result_simulated_flag():
    r = ActionResult(ok=True, simulated=True)
    assert r.ok and r.simulated

def test_browser_command_kinds():
    for kind in ("navigate", "click", "type", "extract", "screenshot"):
        BrowserCommand(kind=kind, arg="x")
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `models.py`**

```python
# src/jarvis/control/models.py
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

class Rect(BaseModel):
    x: int
    y: int
    w: int
    h: int
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

Source = Literal["ax", "applescript", "omni", "browser", "fake"]

class UIElement(BaseModel):
    role: str
    title: str | None = None
    identifier: str | None = None
    value: str | None = None
    frame: Rect
    app: str
    path: list[str] = Field(default_factory=list)
    source: Source
    children_count: int = 0

class UITree(BaseModel):
    root: UIElement
    nodes: list[UIElement] = Field(default_factory=list)

class ActionResult(BaseModel):
    ok: bool
    output: dict = Field(default_factory=dict)
    simulated: bool = False
    reason: str | None = None
    source: Source | None = None

BrowserKind = Literal["navigate", "click", "type", "extract", "screenshot"]

class BrowserCommand(BaseModel):
    kind: BrowserKind
    arg: str | None = None
    text: str | None = None
    selector: str | None = None
```

- [ ] **Step 4: Run — 5 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/control/ tests/control/
git commit -m "feat(control): models (Rect, UIElement, UITree, ActionResult, BrowserCommand)"
```

---

## Task 2: Postcheck helpers

**Files:**
- Create: `src/jarvis/control/postcheck.py`
- Create: `tests/control/test_postcheck.py`

- [ ] **Step 1: Test**

```python
# tests/control/test_postcheck.py
from jarvis.control.postcheck import (
    pixel_diff_changed, ui_state_changed,
)
from jarvis.control.models import UIElement, Rect

def _img(n: int) -> bytes:
    # deterministic fake "image": n bytes of value n
    return bytes([n % 256] * 1024)

def test_pixel_diff_detects_change():
    before = _img(0)
    after = _img(200)
    assert pixel_diff_changed(before, after, threshold=0.01) is True

def test_pixel_diff_unchanged_below_threshold():
    before = _img(42)
    after = bytes([42] * 1023 + [43])   # 1 byte diff out of 1024
    assert pixel_diff_changed(before, after, threshold=0.05) is False

def test_ui_state_changed_on_value_flip():
    before = UIElement(role="AXButton", app="A",
                       frame=Rect(x=0, y=0, w=1, h=1), source="fake",
                       value="off")
    after = before.model_copy(update={"value": "on"})
    assert ui_state_changed(before, after) is True

def test_ui_state_unchanged_when_identical():
    e = UIElement(role="AXButton", app="A",
                  frame=Rect(x=0, y=0, w=1, h=1), source="fake")
    assert ui_state_changed(e, e.model_copy()) is False
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `postcheck.py`**

```python
# src/jarvis/control/postcheck.py
from __future__ import annotations
from jarvis.control.models import UIElement

def pixel_diff_changed(before: bytes, after: bytes, *, threshold: float = 0.02) -> bool:
    """True if more than `threshold` fraction of bytes differ. Works on raw image bytes
    for smoke-level postchecks; real callers should pre-crop to the target region."""
    if len(before) != len(after):
        return True
    n = len(before)
    if n == 0:
        return False
    diffs = sum(1 for a, b in zip(before, after) if a != b)
    return (diffs / n) > threshold

def ui_state_changed(before: UIElement, after: UIElement) -> bool:
    for field in ("title", "value", "identifier", "children_count"):
        if getattr(before, field) != getattr(after, field):
            return True
    # frame movement > 1px counts
    if (abs(before.frame.x - after.frame.x) > 1
        or abs(before.frame.y - after.frame.y) > 1
        or abs(before.frame.w - after.frame.w) > 1
        or abs(before.frame.h - after.frame.h) > 1):
        return True
    return False
```

- [ ] **Step 4: Run — 4 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/control/postcheck.py tests/control/test_postcheck.py
git commit -m "feat(control): postcheck helpers (pixel_diff, ui_state_changed)"
```

---

## Task 3: Adapter protocols + fakes

**Files:**
- Create: `src/jarvis/control/adapters/__init__.py` (empty)
- Create: `src/jarvis/control/adapters/base.py`
- Create: `src/jarvis/control/adapters/fake.py`
- Create: `tests/control/test_fakes.py`

- [ ] **Step 1: Test**

```python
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
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `base.py`**

```python
# src/jarvis/control/adapters/base.py
from __future__ import annotations
from typing import Protocol, runtime_checkable
from pydantic import BaseModel
from jarvis.control.models import ActionResult, BrowserCommand, Rect, UIElement, UITree

class OmniParserUnavailable(RuntimeError):
    """Visual fallback model could not load (weights missing, mlx unavailable, etc.)."""

class DetectedElement(BaseModel):
    label: str
    box: Rect
    confidence: float

@runtime_checkable
class AccessibilityAdapter(Protocol):
    def tree(self, app: str | None = None) -> UITree: ...
    def find(self, query: str, *, app: str | None = None) -> UIElement | None: ...
    def click(self, el: UIElement, *, button: str = "left") -> ActionResult: ...
    def type_text(self, text: str, into: UIElement | None = None) -> ActionResult: ...
    def press(self, keys: list[str]) -> ActionResult: ...
    def scroll(self, dy: int, dx: int = 0, at: UIElement | None = None) -> ActionResult: ...
    def focus_window(self, app: str, title_substr: str | None = None) -> ActionResult: ...
    def open_app(self, name: str) -> ActionResult: ...
    def screenshot(self, region: Rect | None = None) -> bytes: ...

@runtime_checkable
class AppleScriptAdapter(Protocol):
    def run_script(self, script: str) -> ActionResult: ...

@runtime_checkable
class OmniParserAdapter(Protocol):
    def detect(self, screenshot: bytes) -> list[DetectedElement]: ...

@runtime_checkable
class BrowserAdapter(Protocol):
    def run(self, cmd: BrowserCommand) -> ActionResult: ...
```

- [ ] **Step 4: Write `fake.py`**

```python
# src/jarvis/control/adapters/fake.py
from __future__ import annotations
from jarvis.control.adapters.base import (
    AccessibilityAdapter, AppleScriptAdapter, OmniParserAdapter, BrowserAdapter,
    DetectedElement, OmniParserUnavailable,
)
from jarvis.control.models import (
    ActionResult, BrowserCommand, Rect, UIElement, UITree,
)

class FakeAX:
    def __init__(self):
        self._elements: list[UIElement] = []
        self.calls: list[tuple[str, dict]] = []

    def add_element(self, el: UIElement) -> None:
        self._elements.append(el)

    def tree(self, app: str | None = None) -> UITree:
        root = UIElement(role="AXApplication", app=app or "Fake",
                         frame=Rect(x=0, y=0, w=1000, h=800), source="ax",
                         children_count=len(self._elements))
        return UITree(root=root, nodes=[root, *self._elements])

    def find(self, query: str, *, app: str | None = None) -> UIElement | None:
        q = query.lower()
        for e in self._elements:
            if (e.title and q in e.title.lower()) or (e.identifier and q in e.identifier.lower()):
                return e
        return None

    def click(self, el: UIElement, *, button: str = "left") -> ActionResult:
        self.calls.append(("click", {"el": el.title, "button": button}))
        return ActionResult(ok=True, source="ax", output={"clicked": el.title})

    def type_text(self, text: str, into: UIElement | None = None) -> ActionResult:
        self.calls.append(("type", {"text": text, "into": getattr(into, "title", None)}))
        return ActionResult(ok=True, source="ax", output={"typed": text})

    def press(self, keys: list[str]) -> ActionResult:
        self.calls.append(("press", {"keys": keys}))
        return ActionResult(ok=True, source="ax")

    def scroll(self, dy: int, dx: int = 0, at: UIElement | None = None) -> ActionResult:
        self.calls.append(("scroll", {"dx": dx, "dy": dy}))
        return ActionResult(ok=True, source="ax")

    def focus_window(self, app: str, title_substr: str | None = None) -> ActionResult:
        self.calls.append(("focus", {"app": app, "title": title_substr}))
        return ActionResult(ok=True, source="ax")

    def open_app(self, name: str) -> ActionResult:
        self.calls.append(("open_app", {"name": name}))
        return ActionResult(ok=True, source="ax")

    def screenshot(self, region: Rect | None = None) -> bytes:
        self.calls.append(("screenshot", {"region": region.model_dump() if region else None}))
        return b"FAKESCREEN"


class FakeAppleScript:
    def __init__(self, *, result: dict | None = None, fail: bool = False):
        self._result = result or {"ok": True}
        self._fail = fail
        self.scripts: list[str] = []

    def run_script(self, script: str) -> ActionResult:
        self.scripts.append(script)
        if self._fail:
            return ActionResult(ok=False, source="applescript", reason="fake_fail")
        return ActionResult(ok=True, source="applescript", output=self._result)


class FakeOmniParser:
    def __init__(self, *, detections: list[dict] | None = None):
        self._raw = detections or []
        self.calls = 0

    def detect(self, screenshot: bytes) -> list[DetectedElement]:
        self.calls += 1
        return [DetectedElement(**d) for d in self._raw]


class FakeOmniUnavailable:
    def detect(self, screenshot: bytes) -> list[DetectedElement]:
        raise OmniParserUnavailable("weights not loaded (fake)")


class FakeBrowser:
    def __init__(self):
        self.history: list[tuple[str, str | None]] = []

    def run(self, cmd: BrowserCommand) -> ActionResult:
        arg = cmd.arg or cmd.selector or cmd.text
        self.history.append((cmd.kind, arg))
        return ActionResult(ok=True, source="browser", output={"did": cmd.kind, "arg": arg})
```

- [ ] **Step 5: Run — 6 passed.**

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/control/adapters/ tests/control/test_fakes.py
git commit -m "feat(control): adapter protocols + fakes"
```

---

## Task 4: Real adapter stubs

**Files:**
- Create: `src/jarvis/control/adapters/ax.py`
- Create: `src/jarvis/control/adapters/applescript.py`
- Create: `src/jarvis/control/adapters/omniparser.py`
- Create: `src/jarvis/control/adapters/browser.py`

These are *scaffolds* — they import lazily and raise `NotImplementedError` with actionable messages unless `JARVIS_LIVE=1`. Tests exercising real OS are `@pytest.mark.live` and skipped by default.

- [ ] **Step 1: Write `ax.py`**

```python
# src/jarvis/control/adapters/ax.py
from __future__ import annotations
import os
from jarvis.control.adapters.base import AccessibilityAdapter
from jarvis.control.models import ActionResult, Rect, UIElement, UITree

def _live() -> bool:
    return os.environ.get("JARVIS_LIVE") == "1"

class RealAX:
    """Real macOS Accessibility adapter. Requires Accessibility permission.

    Implementation is scaffolded; live calls raise NotImplementedError unless
    JARVIS_LIVE=1 AND pyobjc is present. Wire in a follow-up task.
    """
    def __init__(self):
        if not _live():
            return
        try:
            import ApplicationServices  # noqa: F401  (pyobjc-framework-ApplicationServices)
        except Exception as e:
            raise RuntimeError(
                f"pyobjc ApplicationServices not available: {e}. "
                "Install: pip install -e '.[macos]'"
            ) from e

    def _nope(self, what: str):
        raise NotImplementedError(
            f"RealAX.{what} not wired yet. Set JARVIS_LIVE=1, grant Accessibility "
            "permission in System Settings → Privacy & Security → Accessibility, "
            "and implement this method."
        )

    def tree(self, app: str | None = None) -> UITree: self._nope("tree")
    def find(self, query, *, app=None): self._nope("find")
    def click(self, el, *, button="left"): self._nope("click")
    def type_text(self, text, into=None): self._nope("type_text")
    def press(self, keys): self._nope("press")
    def scroll(self, dy, dx=0, at=None): self._nope("scroll")
    def focus_window(self, app, title_substr=None): self._nope("focus_window")
    def open_app(self, name): self._nope("open_app")
    def screenshot(self, region=None): self._nope("screenshot")
```

- [ ] **Step 2: Write `applescript.py`**

```python
# src/jarvis/control/adapters/applescript.py
from __future__ import annotations
import os, subprocess
from jarvis.control.models import ActionResult

class RealAppleScript:
    """osascript subprocess wrapper. Live by default (no permission needed to run
    osascript, though scripts may request permissions)."""
    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    def run_script(self, script: str) -> ActionResult:
        if os.environ.get("JARVIS_LIVE") != "1":
            return ActionResult(ok=False, source="applescript",
                                reason="JARVIS_LIVE!=1 (dry by default)")
        try:
            r = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=self.timeout,
            )
            if r.returncode != 0:
                return ActionResult(ok=False, source="applescript",
                                    reason=r.stderr.strip() or f"rc={r.returncode}")
            return ActionResult(ok=True, source="applescript",
                                output={"stdout": r.stdout.strip()})
        except subprocess.TimeoutExpired:
            return ActionResult(ok=False, source="applescript", reason="timeout")
```

- [ ] **Step 3: Write `omniparser.py`**

```python
# src/jarvis/control/adapters/omniparser.py
from __future__ import annotations
import os
from jarvis.control.adapters.base import DetectedElement, OmniParserUnavailable

class RealOmniParser:
    """Lazy-loaded OmniParser V2 visual grounder. Falls through to
    OmniParserUnavailable if the model can't load."""
    def __init__(self):
        self._model = None

    def _load(self):
        if os.environ.get("JARVIS_LIVE") != "1":
            raise OmniParserUnavailable("JARVIS_LIVE!=1 (dry by default)")
        try:
            # Real impl: from omniparser import load_v2; self._model = load_v2(...)
            raise OmniParserUnavailable(
                "RealOmniParser not wired yet. Install OmniParser weights to "
                "~/.jarvis/models/omniparser-v2 and implement _load()."
            )
        except Exception as e:
            raise OmniParserUnavailable(str(e)) from e

    def detect(self, screenshot: bytes) -> list[DetectedElement]:
        if self._model is None:
            self._load()
        raise OmniParserUnavailable("not implemented")
```

- [ ] **Step 4: Write `browser.py`**

```python
# src/jarvis/control/adapters/browser.py
from __future__ import annotations
import os
from jarvis.control.models import ActionResult, BrowserCommand

class RealBrowser:
    """Browser-Use adapter (persistent Playwright session). Not wired; runs dry
    unless JARVIS_LIVE=1 and browser-use is installed."""
    def run(self, cmd: BrowserCommand) -> ActionResult:
        if os.environ.get("JARVIS_LIVE") != "1":
            return ActionResult(ok=False, source="browser",
                                reason="JARVIS_LIVE!=1 (dry by default)")
        return ActionResult(
            ok=False, source="browser",
            reason="RealBrowser not wired yet. pip install browser-use and implement run().",
        )
```

- [ ] **Step 5: No tests required for scaffolds (smoke-tested by import only). Verify import works:**

```
python -c "from jarvis.control.adapters.ax import RealAX; from jarvis.control.adapters.applescript import RealAppleScript; from jarvis.control.adapters.omniparser import RealOmniParser; from jarvis.control.adapters.browser import RealBrowser; print('ok')"
```

Expected: `ok`.

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/control/adapters/ax.py src/jarvis/control/adapters/applescript.py src/jarvis/control/adapters/omniparser.py src/jarvis/control/adapters/browser.py
git commit -m "feat(control): real adapter scaffolds (AX, AppleScript, OmniParser, Browser)"
```

---

## Task 5: `ControlPlane` — safe_mode path

**Files:**
- Create: `src/jarvis/control/core.py`
- Create: `tests/control/test_core_safe_mode.py`
- Modify: `src/jarvis/control/__init__.py` — re-export `ControlPlane` + models

- [ ] **Step 1: Test**

```python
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
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `core.py` (safe_mode + read path only in this task; full fall-through in Task 6)**

```python
# src/jarvis/control/core.py
from __future__ import annotations
from jarvis.control.adapters.base import (
    AccessibilityAdapter, AppleScriptAdapter, BrowserAdapter, OmniParserAdapter,
    OmniParserUnavailable,
)
from jarvis.control.models import (
    ActionResult, BrowserCommand, Rect, UIElement, UITree,
)
from jarvis.verifier import VerifierRuntime, verified
from jarvis.verifier.models import ToolCall

class ControlFailed(RuntimeError):
    pass

class ControlPlane:
    def __init__(
        self,
        *,
        verifier: VerifierRuntime,
        ax: AccessibilityAdapter | None = None,
        osa: AppleScriptAdapter | None = None,
        omni: OmniParserAdapter | None = None,
        browser: BrowserAdapter | None = None,
        safe_mode: bool = True,
    ):
        self.verifier = verifier
        self.ax = ax
        self.osa = osa
        self.omni = omni
        self.browser = browser
        self.safe_mode = safe_mode

    # ---- reads (no verifier wrap) ----
    def read_ui(self, app: str | None = None) -> UITree:
        if not self.ax:
            raise ControlFailed("no AX adapter")
        return self.ax.tree(app=app)

    def find(self, query: str, *, app: str | None = None) -> UIElement | None:
        if not self.ax:
            return None
        return self.ax.find(query, app=app)

    def screenshot(self, region: Rect | None = None) -> bytes:
        if not self.ax:
            raise ControlFailed("no AX adapter for screenshot")
        return self.ax.screenshot(region=region)

    # ---- writes (verifier-wrapped) ----
    def _dry_row(self, tool: str, input_: dict) -> ToolCall:
        call = ToolCall(
            tool=tool, input=input_, output={"simulated": True}, ok=True,
            attempts=1, risky=True, approval="dry_run", postcheck="pass",
            latency_ms=0, undo_available=False,
        )
        self.verifier.replay.append(call)
        return call

    def click(self, target: UIElement, *, button: str = "left",
              task_id: str | None = None) -> ActionResult:
        input_ = {"target": target.model_dump(mode="json"), "button": button}
        if self.safe_mode:
            self._dry_row("control.click", input_)
            return ActionResult(ok=True, simulated=True, source=target.source)
        return self._click_live(target, button=button, task_id=task_id)

    def type_text(self, text: str, into: UIElement | None = None,
                  task_id: str | None = None) -> ActionResult:
        input_ = {"text": text, "into": into.model_dump(mode="json") if into else None}
        if self.safe_mode:
            self._dry_row("control.type_text", input_)
            return ActionResult(ok=True, simulated=True, source="ax")
        return self._type_live(text, into=into, task_id=task_id)

    def press(self, keys: list[str], task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.press", {"keys": keys})
            return ActionResult(ok=True, simulated=True, source="ax")
        return self._press_live(keys, task_id=task_id)

    def scroll(self, dy: int, dx: int = 0, at: UIElement | None = None,
               task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.scroll", {"dx": dx, "dy": dy})
            return ActionResult(ok=True, simulated=True, source="ax")
        if not self.ax:
            return ActionResult(ok=False, reason="no AX", source=None)
        return self.ax.scroll(dy, dx=dx, at=at)

    def open_app(self, name: str, task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.open_app", {"name": name})
            return ActionResult(ok=True, simulated=True, source="ax")
        if not self.ax:
            return ActionResult(ok=False, reason="no AX", source=None)
        return self.ax.open_app(name)

    def focus_window(self, app: str, title_substr: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.focus_window", {"app": app, "title": title_substr})
            return ActionResult(ok=True, simulated=True, source="ax")
        if not self.ax:
            return ActionResult(ok=False, reason="no AX", source=None)
        return self.ax.focus_window(app, title_substr=title_substr)

    def browser_do(self, cmd: BrowserCommand, task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row(f"control.browser.{cmd.kind}",
                          {"arg": cmd.arg, "selector": cmd.selector, "text": cmd.text})
            return ActionResult(ok=True, simulated=True, source="browser")
        if not self.browser:
            return ActionResult(ok=False, reason="no BrowserAdapter", source=None)
        return self.browser.run(cmd)

    # ---- live paths (Task 6 implements fall-through) ----
    def _click_live(self, target: UIElement, *, button: str,
                    task_id: str | None) -> ActionResult:
        raise NotImplementedError("live click implemented in Task 6")

    def _type_live(self, text: str, *, into, task_id) -> ActionResult:
        raise NotImplementedError("live type implemented in Task 6")

    def _press_live(self, keys, *, task_id) -> ActionResult:
        raise NotImplementedError("live press implemented in Task 6")
```

- [ ] **Step 4: Populate `src/jarvis/control/__init__.py`**

```python
from jarvis.control.core import ControlPlane, ControlFailed
from jarvis.control.models import (
    ActionResult, BrowserCommand, Rect, UIElement, UITree,
)

__all__ = [
    "ControlPlane", "ControlFailed",
    "ActionResult", "BrowserCommand", "Rect", "UIElement", "UITree",
]
```

- [ ] **Step 5: Run — 3 passed. Full suite `pytest -q` should be 87 + 18 control = 105 (approx).**

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/control/core.py tests/control/test_core_safe_mode.py src/jarvis/control/__init__.py
git commit -m "feat(control): ControlPlane facade + safe_mode dry-run path"
```

---

## Task 6: Live-path fall-through (AX → AppleScript → OmniParser)

**Files:**
- Modify: `src/jarvis/control/core.py` — implement `_click_live`, `_type_live`, `_press_live`, and refactor `click/type_text/press/scroll/open_app/focus_window` to use verifier-wrapped live paths when `safe_mode=False`.
- Create: `tests/control/test_core_fallthrough.py`

- [ ] **Step 1: Test**

```python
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
```

- [ ] **Step 2: Run — expect 6 failing with NotImplementedError on the live paths.**

- [ ] **Step 3: Replace `core.py` with the full version (keeps Task 5 API; implements live paths):**

```python
# src/jarvis/control/core.py
from __future__ import annotations
from jarvis.control.adapters.base import (
    AccessibilityAdapter, AppleScriptAdapter, BrowserAdapter, OmniParserAdapter,
    OmniParserUnavailable,
)
from jarvis.control.models import (
    ActionResult, BrowserCommand, Rect, UIElement, UITree,
)
from jarvis.verifier import VerifierRuntime, verified
from jarvis.verifier.models import ToolCall

class ControlFailed(RuntimeError):
    pass

def _pc_ok(inp: dict, out: dict) -> bool:
    return bool(out.get("ok"))

class ControlPlane:
    def __init__(
        self, *,
        verifier: VerifierRuntime,
        ax: AccessibilityAdapter | None = None,
        osa: AppleScriptAdapter | None = None,
        omni: OmniParserAdapter | None = None,
        browser: BrowserAdapter | None = None,
        safe_mode: bool = True,
    ):
        self.verifier = verifier
        self.ax = ax; self.osa = osa; self.omni = omni; self.browser = browser
        self.safe_mode = safe_mode

    # -- reads --
    def read_ui(self, app: str | None = None) -> UITree:
        if not self.ax: raise ControlFailed("no AX adapter")
        return self.ax.tree(app=app)

    def find(self, query: str, *, app: str | None = None) -> UIElement | None:
        if not self.ax: return None
        return self.ax.find(query, app=app)

    def screenshot(self, region: Rect | None = None) -> bytes:
        if not self.ax: raise ControlFailed("no AX adapter for screenshot")
        return self.ax.screenshot(region=region)

    # -- dry-row helper --
    def _dry_row(self, tool: str, input_: dict) -> None:
        self.verifier.replay.append(ToolCall(
            tool=tool, input=input_, output={"simulated": True}, ok=True,
            attempts=1, risky=True, approval="dry_run", postcheck="pass",
            latency_ms=0, undo_available=False,
        ))

    # -- click --
    def click(self, target: UIElement, *, button: str = "left",
              task_id: str | None = None) -> ActionResult:
        input_ = {"target": target.model_dump(mode="json"), "button": button}
        if self.safe_mode:
            self._dry_row("control.click", input_)
            return ActionResult(ok=True, simulated=True, source=target.source)

        @verified(name="control.click", runtime=self.verifier, risky=True,
                  postcheck=_pc_ok, max_retries=0)
        def _do() -> dict:
            return self._click_fallthrough(target, button=button).model_dump()
        tr = _do(task_id=task_id)
        if tr.ok:
            return ActionResult.model_validate(tr.output)
        return ActionResult(ok=False, reason=tr.reason or "failed", source=None)

    def _click_fallthrough(self, target: UIElement, *, button: str) -> ActionResult:
        # AX first
        if self.ax:
            r = self.ax.click(target, button=button)
            if r.ok:
                return r
        # AppleScript fallback
        if self.osa:
            script = (f'tell application "System Events" to '
                      f'click (first button whose title is "{target.title or ""}")')
            r = self.osa.run_script(script)
            if r.ok:
                return r.model_copy(update={"source": "applescript"})
        # OmniParser visual fallback
        if self.omni and self.ax:
            try:
                shot = self.ax.screenshot()
                dets = self.omni.detect(shot)
                match = next((d for d in dets
                              if target.title and target.title.lower() in d.label.lower()), None)
                if match:
                    cx, cy = match.box.center()
                    synthetic = UIElement(
                        role=target.role, title=target.title, app=target.app,
                        frame=match.box, source="omni",
                    )
                    if self.ax:
                        r = self.ax.click(synthetic, button=button)
                        if r.ok:
                            return r.model_copy(update={"source": "omni"})
            except OmniParserUnavailable:
                pass
        return ActionResult(ok=False, reason="all control layers failed", source=None)

    # -- type --
    def type_text(self, text: str, into: UIElement | None = None,
                  task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.type_text",
                          {"text": text, "into": into.model_dump(mode="json") if into else None})
            return ActionResult(ok=True, simulated=True, source="ax")

        @verified(name="control.type_text", runtime=self.verifier, risky=True,
                  postcheck=_pc_ok, max_retries=0)
        def _do() -> dict:
            if not self.ax:
                return ActionResult(ok=False, reason="no AX").model_dump()
            return self.ax.type_text(text, into=into).model_dump()
        tr = _do(task_id=task_id)
        return ActionResult.model_validate(tr.output) if tr.ok else \
               ActionResult(ok=False, reason=tr.reason or "failed")

    # -- press --
    def press(self, keys: list[str], task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.press", {"keys": keys})
            return ActionResult(ok=True, simulated=True, source="ax")

        @verified(name="control.press", runtime=self.verifier, risky=True,
                  postcheck=_pc_ok, max_retries=0)
        def _do() -> dict:
            if not self.ax:
                return ActionResult(ok=False, reason="no AX").model_dump()
            return self.ax.press(keys).model_dump()
        tr = _do(task_id=task_id)
        return ActionResult.model_validate(tr.output) if tr.ok else \
               ActionResult(ok=False, reason=tr.reason or "failed")

    # -- scroll / focus / open_app / browser --
    def scroll(self, dy: int, dx: int = 0, at: UIElement | None = None,
               task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.scroll", {"dx": dx, "dy": dy})
            return ActionResult(ok=True, simulated=True, source="ax")
        if not self.ax: return ActionResult(ok=False, reason="no AX")
        return self.ax.scroll(dy, dx=dx, at=at)

    def focus_window(self, app: str, title_substr: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.focus_window", {"app": app, "title": title_substr})
            return ActionResult(ok=True, simulated=True, source="ax")
        if not self.ax: return ActionResult(ok=False, reason="no AX")
        return self.ax.focus_window(app, title_substr=title_substr)

    def open_app(self, name: str, task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row("control.open_app", {"name": name})
            return ActionResult(ok=True, simulated=True, source="ax")

        @verified(name="control.open_app", runtime=self.verifier, risky=True,
                  postcheck=_pc_ok, max_retries=0)
        def _do() -> dict:
            if not self.ax: return ActionResult(ok=False, reason="no AX").model_dump()
            return self.ax.open_app(name).model_dump()
        tr = _do(task_id=task_id)
        return ActionResult.model_validate(tr.output) if tr.ok else \
               ActionResult(ok=False, reason=tr.reason or "failed")

    def browser_do(self, cmd: BrowserCommand, task_id: str | None = None) -> ActionResult:
        if self.safe_mode:
            self._dry_row(f"control.browser.{cmd.kind}",
                          {"arg": cmd.arg, "selector": cmd.selector, "text": cmd.text})
            return ActionResult(ok=True, simulated=True, source="browser")
        if not self.browser:
            return ActionResult(ok=False, reason="no BrowserAdapter")
        is_risky = cmd.kind in ("navigate", "click", "type")

        @verified(name=f"control.browser.{cmd.kind}", runtime=self.verifier,
                  risky=is_risky, postcheck=_pc_ok, max_retries=0)
        def _do() -> dict:
            return self.browser.run(cmd).model_dump()
        tr = _do(task_id=task_id)
        return ActionResult.model_validate(tr.output) if tr.ok else \
               ActionResult(ok=False, reason=tr.reason or "failed")
```

- [ ] **Step 4: Run — 6 passed in test_core_fallthrough.py; re-run test_core_safe_mode.py (still 3 passed); full suite.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/control/core.py tests/control/test_core_fallthrough.py
git commit -m "feat(control): live-path fall-through (AX → AppleScript → OmniParser)"
```

---

## Task 7: Browser-do + acceptance

**Files:**
- Create: `tests/control/test_core_browser.py`
- Create: `tests/control/test_acceptance.py`

- [ ] **Step 1: Browser test**

```python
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
```

- [ ] **Step 2: Acceptance**

```python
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
```

- [ ] **Step 3: Run — 5 passed total (2 browser + 3 acceptance).**

- [ ] **Step 4: Full suite `pytest -q` — expect ~108 passed.**

- [ ] **Step 5: Commit**

```bash
git add tests/control/test_core_browser.py tests/control/test_acceptance.py
git commit -m "test(control): browser + end-to-end acceptance"
```

---

## Self-review

- Every spec section mapped:
  - §3 action contract → Task 5 + 6
  - §4 adapters → Tasks 3 + 4
  - §5 facade + safe_mode → Tasks 5 + 6
  - §6 UIElement/UITree → Task 1
  - §7 testability → Fake adapters (Task 3)
  - §8 failure modes → fall-through tests (Task 6) + `OmniParserUnavailable`
  - §9 acceptance criteria → Task 7
- No placeholders; all code blocks complete.
- Type / method names consistent: `ControlPlane`, `ActionResult(simulated, source)`, `ControlFailed`, adapter protocol names.
- Real adapters (Task 4) are explicit scaffolds with actionable NotImplementedError messages — aligns with the same pattern the orchestrator backends use.
