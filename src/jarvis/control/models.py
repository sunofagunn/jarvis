# src/jarvis/control/models.py
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field

class Rect(BaseModel):
    x: int
    y: int
    w: int
    h: int
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

Source = Literal["ax", "applescript", "omni", "browser", "fake"]

class UIElement(BaseModel):
    role: str
    title: str | None = None
    identifier: str | None = None
    value: str | None = None
    frame: Rect
    app: str
    path: list[str] = Field(default_factory=list)
    source: Source
    children_count: int = 0

class UITree(BaseModel):
    root: UIElement
    nodes: list[UIElement] = Field(default_factory=list)

class ActionResult(BaseModel):
    ok: bool
    output: dict = Field(default_factory=dict)
    simulated: bool = False
    reason: str | None = None
    source: Source | None = None

BrowserKind = Literal["navigate", "click", "type", "extract", "screenshot"]

class BrowserCommand(BaseModel):
    kind: BrowserKind
    arg: str | None = None
    text: str | None = None
    selector: str | None = None
