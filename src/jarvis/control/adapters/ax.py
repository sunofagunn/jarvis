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
