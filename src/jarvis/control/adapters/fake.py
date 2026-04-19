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
