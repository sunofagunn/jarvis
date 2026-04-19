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
