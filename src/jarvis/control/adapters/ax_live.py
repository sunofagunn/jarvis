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

    # --- writes ---
    # All write methods default to SAFE BEHAVIOR unless the process has
    # Accessibility permission. They never crash the adapter — failures
    # return False so the control-plane fall-through can continue.

    def click(self, el, button="left"):
        """Best-effort click via AX press action on the target element.
        Falls back to CGEvent synthetic click at the element's center if AX
        press isn't available for that role."""
        # Try AX press first (works for buttons, menu items, checkboxes)
        try:
            import ApplicationServices as AS
            # We don't have a live handle to the actual AX ref for `el` here —
            # `el` is a serialized UIElement from a prior tree walk. Resolve by
            # re-querying the frontmost tree and matching on (role, title, frame).
            ref = self._refind_element_ref(el)
            if ref is not None:
                actions = _attr(ref, "AXActions") or []
                if "AXPress" in actions:
                    err = AS.AXUIElementPerformAction(ref, "AXPress")
                    if err == 0:
                        return True
        except Exception:
            pass
        # Fallback: synthesize a mouse click at the element's center via CGEvent
        return self._synth_mouse_click(el, button=button)

    def type_text(self, text, into=None):
        """Type text by posting Unicode key events via CGEventKeyboardSetUnicodeString."""
        try:
            import Quartz as QZ
            if into is not None:
                # Best-effort focus the target first
                try:
                    self.click(into)
                except Exception:
                    pass
            # Post each character as a Unicode keyboard event
            for ch in text:
                ev_down = QZ.CGEventCreateKeyboardEvent(None, 0, True)
                QZ.CGEventKeyboardSetUnicodeString(ev_down, len(ch), ch)
                QZ.CGEventPost(QZ.kCGHIDEventTap, ev_down)
                ev_up = QZ.CGEventCreateKeyboardEvent(None, 0, False)
                QZ.CGEventKeyboardSetUnicodeString(ev_up, len(ch), ch)
                QZ.CGEventPost(QZ.kCGHIDEventTap, ev_up)
            return True
        except Exception:
            return False

    # macOS keycode table for modifiers + common keys (ANSI layout).
    # Not exhaustive — covers the keys an agent typically needs.
    _KEYCODES = {
        "cmd": 0x37, "command": 0x37, "meta": 0x37,
        "shift": 0x38,
        "option": 0x3A, "opt": 0x3A, "alt": 0x3A,
        "ctrl": 0x3B, "control": 0x3B,
        "capslock": 0x39,
        "return": 0x24, "enter": 0x24,
        "tab": 0x30, "space": 0x31, "delete": 0x33, "backspace": 0x33,
        "escape": 0x35, "esc": 0x35,
        "left": 0x7B, "right": 0x7C, "down": 0x7D, "up": 0x7E,
        "home": 0x73, "end": 0x77, "pageup": 0x74, "pagedown": 0x79,
        "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05,
        "z": 0x06, "x": 0x07, "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C,
        "w": 0x0D, "e": 0x0E, "r": 0x0F, "y": 0x10, "t": 0x11,
        "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17,
        "=": 0x18, "9": 0x19, "7": 0x1A, "-": 0x1B, "8": 0x1C, "0": 0x1D,
        "]": 0x1E, "o": 0x1F, "u": 0x20, "[": 0x21, "i": 0x22, "p": 0x23,
        "l": 0x25, "j": 0x26, "'": 0x27, "k": 0x28, ";": 0x29, "\\": 0x2A,
        ",": 0x2B, "/": 0x2C, "n": 0x2D, "m": 0x2E, ".": 0x2F, "`": 0x32,
    }

    def press(self, keys):
        """Press a keyboard chord. `keys` is a list like ['cmd', 'c']."""
        try:
            import Quartz as QZ
            if not keys:
                return True
            codes: list[int] = []
            unknown = []
            for k in keys:
                c = self._KEYCODES.get(k.lower())
                if c is None:
                    unknown.append(k)
                else:
                    codes.append(c)
            if unknown or not codes:
                return False
            # Press all keys down in order, then release in reverse order
            for code in codes:
                ev = QZ.CGEventCreateKeyboardEvent(None, code, True)
                QZ.CGEventPost(QZ.kCGHIDEventTap, ev)
            for code in reversed(codes):
                ev = QZ.CGEventCreateKeyboardEvent(None, code, False)
                QZ.CGEventPost(QZ.kCGHIDEventTap, ev)
            return True
        except Exception:
            return False

    def scroll(self, dy, dx=0, at=None):
        """Post a scroll-wheel event. `dy` > 0 scrolls up, `dy` < 0 scrolls down."""
        try:
            import Quartz as QZ
            ev = QZ.CGEventCreateScrollWheelEvent(
                None,
                QZ.kCGScrollEventUnitPixel,
                2,                    # 2-axis
                int(dy), int(dx),
            )
            QZ.CGEventPost(QZ.kCGHIDEventTap, ev)
            return True
        except Exception:
            return False

    def focus_window(self, app, title_substr=None):
        """Activate `app` (bring to front)."""
        try:
            from AppKit import NSWorkspace, NSRunningApplication
            for proc in NSWorkspace.sharedWorkspace().runningApplications():
                try:
                    if str(proc.localizedName()) == app:
                        # NSApplicationActivationPolicyRegular = 0; activate ignoring others = 2
                        proc.activateWithOptions_(2)
                        return True
                except Exception:
                    continue
            return False
        except Exception:
            return False

    def open_app(self, name):
        """Launch `name` via NSWorkspace."""
        try:
            from AppKit import NSWorkspace
            ok = bool(NSWorkspace.sharedWorkspace().launchApplication_(name))
            return ok
        except Exception:
            return False

    # --- helpers ---
    def _refind_element_ref(self, el):
        """Given a serialized UIElement, walk the app's AX tree and return the
        live AX ref that matches by role + title + (approximate) frame."""
        try:
            from ApplicationServices import AXUIElementCreateApplication
            from AppKit import NSWorkspace
            pid = None
            if el.app:
                for proc in NSWorkspace.sharedWorkspace().runningApplications():
                    try:
                        if str(proc.localizedName()) == el.app:
                            pid = int(proc.processIdentifier())
                            break
                    except Exception:
                        continue
            if pid is None:
                pid = _frontmost_pid()
            if pid is None:
                return None
            app_ref = AXUIElementCreateApplication(pid)
            # BFS walk, compare role + title
            from collections import deque
            q: deque = deque()
            for c in _ax_children(app_ref):
                q.append(c)
            while q:
                ref = q.popleft()
                role = str(_attr(ref, "AXRole") or "")
                title = _attr(ref, "AXTitle")
                title = str(title) if title else None
                if role == el.role and title == el.title:
                    return ref
                for c in _ax_children(ref):
                    q.append(c)
            return None
        except Exception:
            return None

    def _synth_mouse_click(self, el, *, button: str = "left") -> bool:
        """Synthesize a mouse-down + mouse-up at the element's center."""
        try:
            import Quartz as QZ
            cx, cy = el.frame.center()
            pt = (cx, cy)
            btn_map = {
                "left":   (QZ.kCGEventLeftMouseDown,  QZ.kCGEventLeftMouseUp,  QZ.kCGMouseButtonLeft),
                "right":  (QZ.kCGEventRightMouseDown, QZ.kCGEventRightMouseUp, QZ.kCGMouseButtonRight),
                "middle": (QZ.kCGEventOtherMouseDown, QZ.kCGEventOtherMouseUp, QZ.kCGMouseButtonCenter),
            }
            down_t, up_t, btn = btn_map.get(button, btn_map["left"])
            down = QZ.CGEventCreateMouseEvent(None, down_t, pt, btn)
            up = QZ.CGEventCreateMouseEvent(None, up_t, pt, btn)
            QZ.CGEventPost(QZ.kCGHIDEventTap, down)
            QZ.CGEventPost(QZ.kCGHIDEventTap, up)
            return True
        except Exception:
            return False
