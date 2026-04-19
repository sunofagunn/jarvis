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
