# tests/control/test_models.py
from jarvis.control.models import (
    Rect, UIElement, UITree, ActionResult, BrowserCommand,
)

def test_rect_center():
    r = Rect(x=10, y=20, w=30, h=40)
    assert r.center() == (25, 40)

def test_uielement_defaults():
    e = UIElement(role="AXButton", app="Safari",
                  frame=Rect(x=0, y=0, w=10, h=10), source="ax")
    assert e.title is None and e.children_count == 0 and e.path == []

def test_uitree_traversal():
    root = UIElement(role="AXApplication", app="Safari",
                     frame=Rect(x=0, y=0, w=1000, h=800), source="ax",
                     children_count=1)
    child = UIElement(role="AXWindow", app="Safari",
                      frame=Rect(x=0, y=0, w=1000, h=800), source="ax")
    tree = UITree(root=root, nodes=[root, child])
    assert len(tree.nodes) == 2

def test_action_result_simulated_flag():
    r = ActionResult(ok=True, simulated=True)
    assert r.ok and r.simulated

def test_browser_command_kinds():
    for kind in ("navigate", "click", "type", "extract", "screenshot"):
        BrowserCommand(kind=kind, arg="x")
