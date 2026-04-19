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
