"""Real pyobjc-backed AX engine — read operations only for safety.

Write operations (click, type, press) are not implemented here; the
_DummyEngine fallback remains for those. Live reads (tree, find, screenshot)
are safe to run on a normal user session with Accessibility permission.

Activate by passing engine=PyObjCAXEngine() into RealAX, or by setting
JARVIS_LIVE=1 with pyobjc installed (the default resolver picks this up).
"""
from __future__ import annotations
from typing import Iterator
from jarvis.control.models import ActionResult, Rect, UIElement


def _frontmost_app_name() -> str:
    try:
        from AppKit import NSWorkspace
        ws = NSWorkspace.sharedWorkspace()
        app = ws.frontmostApplication()
        if app:
            return str(app.localizedName())
    except Exception:
        pass
    # CLI-launched Python often has no "frontmost" — fall back to first
    # regular-activation GUI app we can see running.
    try:
        from AppKit import NSWorkspace, NSApplicationActivationPolicyRegular
        for proc in NSWorkspace.sharedWorkspace().runningApplications():
            try:
                if int(proc.activationPolicy()) == NSApplicationActivationPolicyRegular:
                    name = proc.localizedName()
                    if name:
                        return str(name)
            except Exception:
                continue
    except Exception:
        pass
    return ""


def _frontmost_pid() -> int | None:
    try:
        from AppKit import NSWorkspace
        ws = NSWorkspace.sharedWorkspace()
        app = ws.frontmostApplication()
        if app:
            return int(app.processIdentifier())
    except Exception:
        pass
    try:
        from AppKit import NSWorkspace, NSApplicationActivationPolicyRegular
        for proc in NSWorkspace.sharedWorkspace().runningApplications():
            try:
                if int(proc.activationPolicy()) == NSApplicationActivationPolicyRegular:
                    return int(proc.processIdentifier())
            except Exception:
                continue
    except Exception:
        pass
    return None


def _running_gui_apps() -> list[tuple[str, int]]:
    """List (name, pid) for every running GUI app with regular activation policy."""
    out: list[tuple[str, int]] = []
    try:
        from AppKit import NSWorkspace, NSApplicationActivationPolicyRegular
        for proc in NSWorkspace.sharedWorkspace().runningApplications():
            try:
                if int(proc.activationPolicy()) != NSApplicationActivationPolicyRegular:
                    continue
                name = proc.localizedName()
                pid = int(proc.processIdentifier())
                if name:
                    out.append((str(name), pid))
            except Exception:
                continue
    except Exception:
        pass
    return out


def _attr(ref, name: str):
    from ApplicationServices import AXUIElementCopyAttributeValue
    err, val = AXUIElementCopyAttributeValue(ref, name, None)
    if err != 0:
        return None
    return val


def _ax_children(ref) -> list:
    out = _attr(ref, "AXChildren") or []
    try:
        return list(out)
    except Exception:
        return []


def _rect_from_ax_element(ref) -> Rect:
    """Best-effort extraction of the element's frame. AX returns AXValue objects
    that require AXValueGetValue; if anything goes wrong we fall back to a zero rect."""
    try:
        import ApplicationServices as AS
        import Quartz as QZ
        pos_v = _attr(ref, "AXPosition")
        size_v = _attr(ref, "AXSize")
        x = y = w = h = 0
        if pos_v is not None:
            ok, p = AS.AXValueGetValue(pos_v, AS.kAXValueCGPointType, None)
            if ok and p is not None:
                x, y = int(p.x), int(p.y)
        if size_v is not None:
            ok, s = AS.AXValueGetValue(size_v, AS.kAXValueCGSizeType, None)
            if ok and s is not None:
                w, h = int(s.width), int(s.height)
        return Rect(x=x, y=y, w=w, h=h)
    except Exception:
        return Rect(x=0, y=0, w=0, h=0)


def _to_uielement(ref, app_name: str, role_hint: str | None = None,
                  path: list[str] | None = None) -> UIElement:
    role = role_hint or (_attr(ref, "AXRole") or "AXUnknown")
    title = _attr(ref, "AXTitle")
    identifier = _attr(ref, "AXIdentifier")
    value_raw = _attr(ref, "AXValue")
    value = str(value_raw) if value_raw is not None and not isinstance(value_raw, (list, dict)) else None
    frame = _rect_from_ax_element(ref)
    children_count = len(_ax_children(ref))
    return UIElement(
        role=str(role),
        title=str(title) if title else None,
        identifier=str(identifier) if identifier else None,
        value=value,
        frame=frame,
        app=app_name,
        path=path or [],
        source="ax",
        children_count=children_count,
    )


def _walk_children(ref, app_name: str, depth_limit: int = 3,
                   path: list[str] | None = None) -> Iterator[UIElement]:
    """Breadth-first walk up to `depth_limit` levels; yields UIElement nodes."""
    from collections import deque
    q: deque[tuple[object, int, list[str]]] = deque()
    q.append((ref, 0, path or []))
    while q:
        node, depth, p = q.popleft()
        el = _to_uielement(node, app_name, path=p)
        yield el
        if depth >= depth_limit:
            continue
        for child in _ax_children(node):
            q.append((child, depth + 1, p + [el.role]))


class PyObjCAXEngine:
    """Read-only live AX engine backed by pyobjc.

    Safe to run on a normal user session. Write operations raise
    NotImplementedError — use the _DummyEngine fallback, which tells the
    user how to wire real writes when they're ready.
    """

    def __init__(self, *, depth_limit: int = 3):
        self.depth_limit = depth_limit

    def _app_element(self, app: str | None):
        from ApplicationServices import AXUIElementCreateApplication
        pid = _frontmost_pid() if app is None else None
        if app is not None:
            # Look up by name; fall back to frontmost pid if not found
            try:
                from AppKit import NSWorkspace
                ws = NSWorkspace.sharedWorkspace()
                for proc in ws.runningApplications():
                    if str(proc.localizedName()) == app:
                        pid = int(proc.processIdentifier())
                        break
            except Exception:
                pass
        if pid is None:
            return None
        return AXUIElementCreateApplication(pid)

    # --- reads ---
    def tree_for_frontmost(self, app: str | None = None) -> list[UIElement]:
        app_ref = self._app_element(app)
        if app_ref is None:
            return []
        app_name = app or _frontmost_app_name()
        elements: list[UIElement] = []
        try:
            for child in _ax_children(app_ref):
                for el in _walk_children(child, app_name, self.depth_limit):
                    elements.append(el)
                    if len(elements) >= 200:
                        return elements
        except Exception:
            pass
        return elements

    def find_by_query(self, query: str, app: str | None = None) -> UIElement | None:
        q = (query or "").lower()
        if not q:
            return None
        for el in self.tree_for_frontmost(app=app):
            hit = False
            for field in (el.title, el.identifier, el.value):
                if field and q in str(field).lower():
                    hit = True
                    break
            if hit:
                return el
        return None

    def screenshot(self, region: Rect | None = None) -> bytes:
        """Return PNG bytes of the main display (or a region of it)."""
        try:
            import Quartz as QZ
            import Cocoa  # noqa: F401
            from AppKit import NSBitmapImageRep, NSPNGFileType
            if region is None:
                rect = QZ.CGRectInfinite
            else:
                rect = QZ.CGRectMake(region.x, region.y, region.w, region.h)
            image = QZ.CGWindowListCreateImage(
                rect,
                QZ.kCGWindowListOptionOnScreenOnly,
                QZ.kCGNullWindowID,
                QZ.kCGWindowImageBoundsIgnoreFraming,
            )
            if image is None:
                return b""
            rep = NSBitmapImageRep.alloc().initWithCGImage_(image)
            png = rep.representationUsingType_properties_(NSPNGFileType, None)
            return bytes(png) if png else b""
        except Exception:
            return b""

    # --- writes (unimplemented; raise so _DummyEngine's instructional message stands) ---
    def click(self, el, button):
        raise NotImplementedError(
            "PyObjCAXEngine.click not implemented. Use AXUIElementPerformAction("
            "ref, kAXPressAction) once you've verified the target is press-safe. "
            "For v1 we stay read-only to prevent accidental mutations."
        )

    def type_text(self, text, into):
        raise NotImplementedError(
            "PyObjCAXEngine.type_text not implemented. Use CGEventKeyboardSetUnicodeString "
            "on CGEventCreateKeyboardEvent to post Unicode text."
        )

    def press(self, keys):
        raise NotImplementedError(
            "PyObjCAXEngine.press not implemented. Post CGEventCreateKeyboardEvent for each "
            "key + CGEventPostTapLocation with kCGHIDEventTap."
        )

    def scroll(self, dy, dx, at):
        raise NotImplementedError(
            "PyObjCAXEngine.scroll not implemented. Post CGEventCreateScrollWheelEvent."
        )

    def focus_window(self, app, title_substr):
        raise NotImplementedError(
            "PyObjCAXEngine.focus_window not implemented. Call NSRunningApplication."
            "activateWithOptions_ on the target app."
        )

    def open_app(self, name):
        raise NotImplementedError(
            "PyObjCAXEngine.open_app not implemented. Use NSWorkspace."
            "launchApplication_."
        )
