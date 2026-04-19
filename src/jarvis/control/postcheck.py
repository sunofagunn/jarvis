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
