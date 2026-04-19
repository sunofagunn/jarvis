# Control Plane — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Depends on:** memory + verifier shipped
**Status:** Draft for user review

## 1. Purpose

Give Jarvis safe, layered control of the Mac: read the UI, click buttons, type text, press keys, scroll, screenshot, drive the browser. Layered fallback: **Accessibility API first → AppleScript/JXA second → OmniParser V2 visual fallback third → Browser-Use for web**. Every mutating action flows through the verifier (approval gate + postcheck + replay log + retry-once-then-ask).

This is the subsystem that actually *does* things on your machine, so it is defensive by default: `safe_mode=True` at construction unless you flip it off.

## 2. Non-goals

- Windows / Linux support (v1 is macOS).
- Arbitrary shell command execution (separate `ShellTool` in a follow-up with a stricter allowlist).
- Training OmniParser or fine-tuning visual grounding — we use the published V2 weights as-is.
- Screen recording / OCR pipelines beyond what OmniParser + macOS Vision provide.

## 3. The action contract

One unified `Action` surface. Every capability below is a typed method on `ControlPlane`:

| Method | Read/Write | Default risky flag |
|---|---|---|
| `screenshot(region=None) -> bytes` | R | false |
| `read_ui(strategy=auto) -> UITree` | R | false |
| `find(query: str) -> UIElement \| None` | R | false |
| `click(target, button="left") -> ActionResult` | W | **true** |
| `type_text(text: str, into=None) -> ActionResult` | W | **true** |
| `press(keys: list[str]) -> ActionResult` | W | **true** |
| `scroll(dy: int, dx=0, at=None) -> ActionResult` | W | false |
| `open_app(name: str) -> ActionResult` | W | **true** |
| `focus_window(app: str, title_substr=None) -> ActionResult` | W | false |
| `browser(cmd: BrowserCommand) -> ActionResult` | W | **true** (for navigate/click/type) |

`target` is a `UIElement` (preferred — has role + identifier from AX) OR a `(x, y)` point OR a natural-language descriptor resolved via `find()`.

Every W call is wrapped in `@verified(name="control.<method>", risky=<flag>, postcheck=<per-method>)`.

## 4. Layered adapters

Each capability is attempted through adapters in order:

```
click("Send")
  ├─ try AccessibilityAdapter.find("Send").click()       ← native, fast, reliable
  │     └─ falls through if element not found / no AX in that app
  ├─ try AppleScriptAdapter.click_menu_or_button("Send") ← menu items + scriptable apps
  │     └─ falls through on error
  ├─ try OmniParserAdapter.screenshot → detect → click at box.center  ← visual fallback
  │     └─ falls through only on visual model failure
  └─ raise ControlFailed
```

A single `click()` call postchecks by taking a post-action screenshot and verifying *something* changed in the region of the clicked element (pixel-diff threshold) OR that a matching UI element exists in a different state. Failure → retry once → `ask_human`.

### 4.1 AccessibilityAdapter

Wraps PyObjC / `pyatom` against the macOS Accessibility API. Requires user to grant the Jarvis process Accessibility permission (one-time macOS System Settings prompt; the HUD guides through it). Exposes:

- `tree(app=frontmost) -> UITree`
- `find(query: str, *, app=None) -> UIElement | None` — matches by AX role + title + identifier; query is free-form.
- `UIElement.click()`, `.value`, `.set_value(str)`, `.press_action(name)`.

### 4.2 AppleScriptAdapter

`osascript` subprocess with a small template library under `src/jarvis/control/osascript/`. Covers the apps AX can't reach well: System Settings, some sandboxed apps, menu-bar items. Returns stdout and exit code; postcheck parses structured output.

### 4.3 OmniParserAdapter

Runs OmniParser V2 against a screenshot. Returns a list of `DetectedElement(box, label, confidence)`. Used purely as a *fallback grounder* — we translate box centers to click points. Costly (~300–800 ms per call on M1 Max), so it runs only when AX and AppleScript both miss.

Model load is lazy (first call pays the cost). Loader tries `mlx` backend first, then `torch` CPU, then fails gracefully with an `OmniParserUnavailable` exception that the caller treats as "last layer is gone, raise `ControlFailed`."

### 4.4 BrowserAdapter (Browser-Use)

A separate adapter because DOM-aware targeting dominates pixel-based approaches for web. `browser(BrowserCommand(...))` dispatches to a persistent Playwright session via Browser-Use. Commands: `navigate(url)`, `click(selector_or_text)`, `type(selector, text)`, `extract(query)`, `screenshot()`. Browser commands never fall through to OmniParser — if the browser fails, it fails honestly.

## 5. `ControlPlane` facade

```python
class ControlPlane:
    def __init__(
        self,
        *,
        verifier: VerifierRuntime,
        memory: Memory | None = None,
        safe_mode: bool = True,
        ax: AccessibilityAdapter | None = None,
        osa: AppleScriptAdapter | None = None,
        omni: OmniParserAdapter | None = None,
        browser: BrowserAdapter | None = None,
    ):
        ...
```

`safe_mode=True` converts every W call to a **dry run**: the action is logged to the replay log with `approval="dry_run"`, postcheck is skipped, and `ActionResult(ok=True, simulated=True)` is returned. Lets the user observe what Jarvis *would* do before granting real control.

`safe_mode=False` makes it live. Toggling safe-mode is itself a risky action (flipping it writes a special `VerifierEvent(kind="warning", message="safe_mode=off")` and requires one explicit user acknowledgment).

## 6. UIElement and UITree models

```python
class UIElement(BaseModel):
    role: str               # "AXButton", "AXTextField", ...
    title: str | None
    identifier: str | None
    value: str | None
    frame: Rect             # {x, y, w, h} screen coords
    app: str
    path: list[str]         # breadcrumb of parent roles
    source: Literal["ax", "applescript", "omni"]
    children_count: int = 0
```

`UITree` is a shallow snapshot (depth ≤ 4 by default) of the frontmost app. Full-tree dumps only on demand.

## 7. Isolation & testability

- Each adapter has a `Fake…Adapter` double returning canned UI trees / action results.
- `ControlPlane` unit tests use fakes; never touch real mouse/keyboard.
- One `@pytest.mark.live` suite actually moves the mouse (requires Accessibility permission) — skipped by default via `pytest -m "not live"`.
- Postcheck implementations are pure functions taking `(before_state, after_state) -> PostcheckResult`. Unit-tested in isolation.

## 8. Failure modes

- **Accessibility permission denied** → first action emits a one-time HUD banner with a link to System Settings. `ControlPlane` degrades to AppleScript+OmniParser until granted.
- **App not scriptable** → AppleScript returns a specific exit code; adapter catches and falls through to OmniParser.
- **OmniParser load failed** → `OmniParserUnavailable`. The first two adapters still work. Log a HUD warning once per session.
- **Browser-Use session crashed** → restart session lazily on next `browser()` call.
- **Pixel-diff postcheck is false negative** (e.g., clicking a button that shows an invisible menu) → user can override postcheck per-method via `postcheck_override` kwarg.

## 9. Acceptance criteria

- In `safe_mode=True`, `click(UIElement(...))` writes one replay row with `approval="dry_run"`, does not call the real AX adapter, returns `simulated=True`.
- In `safe_mode=False` with a FakeAX adapter whose `click` returns ok: one replay row, `ok=True`, postcheck uses the fake's before/after screenshot hashes.
- AX returns None → AppleScript adapter called; AppleScript returns error → OmniParser adapter called; OmniParser returns `OmniParserUnavailable` → `ControlFailed`.
- `read_ui()` returns a tree whose root role is `AXApplication` in the fake adapter.
- `browser(navigate("https://x"))` calls BrowserAdapter exactly once and does not touch AX/AppleScript/Omni.
- 50 sequential `read_ui()` calls (read-only, not wrapped in verifier) complete under 500 ms with fakes.

## 10. Resolved decisions

- **Default safe_mode=True.** Unsafe to ship `False` by default on a real machine.
- **Adapter order locked:** AX → AppleScript → OmniParser. Browser bypasses this chain.
- **Postcheck:** pixel-diff on the targeted element region, threshold 2% changed pixels. Overridable.
- **OmniParser weights:** downloaded on first use from the Hugging Face checkpoint cached at `~/.jarvis/models/omniparser-v2`. If HF is unreachable, fail loudly — don't silently pretend the visual fallback works.
- **No global hotkey trigger** in v1 (that's the HUD's job).
