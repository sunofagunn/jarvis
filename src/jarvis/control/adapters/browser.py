# src/jarvis/control/adapters/browser.py
from __future__ import annotations
import os
from typing import Protocol, runtime_checkable
from jarvis.control.models import ActionResult, BrowserCommand


@runtime_checkable
class BrowserEngine(Protocol):
    def dispatch(self, cmd: dict) -> dict: ...


def _try_import_browser_use() -> bool:
    try:
        import browser_use  # noqa: F401
        return True
    except Exception:
        return False


class _DummyBrowserEngine:
    def __init__(self, *, live: bool, available: bool):
        self._live = live
        self._ok = available
    def dispatch(self, cmd: dict) -> dict:
        if not self._live:
            return {"ok": False, "reason": "JARVIS_LIVE!=1 (default engine gated)"}
        if not self._ok:
            return {"ok": False,
                    "reason": "browser-use not installed. pip install -e '.[browser]'"}
        return {"ok": False,
                "reason": "RealBrowser live dispatch not yet wired; implement Playwright session here."}


class RealBrowser:
    """Browser-Use (Playwright) adapter behind an engine seam."""
    def __init__(
        self, *,
        engine: BrowserEngine | None = None,
        _browser_use_available: bool | None = None,
    ):
        live = os.environ.get("JARVIS_LIVE") == "1"
        available = (_browser_use_available if _browser_use_available is not None
                     else _try_import_browser_use())
        self._engine = engine or _DummyBrowserEngine(live=live, available=available)

    def run(self, cmd: BrowserCommand) -> ActionResult:
        payload = cmd.model_dump(mode="json")
        try:
            result = self._engine.dispatch(payload)
        except Exception as e:
            return ActionResult(ok=False, source="browser", reason=str(e))
        ok = bool(result.get("ok", False))
        return ActionResult(
            ok=ok, source="browser",
            output={"did": cmd.kind, "result": result.get("output")}
                if ok else {"did": cmd.kind},
            reason=None if ok else (result.get("reason") or "browser returned failure"),
        )
