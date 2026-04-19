# src/jarvis/orchestrator/router.py
from __future__ import annotations
import re
from dataclasses import dataclass, field

# (pattern, backend, confidence)
DEFAULT_RULES: list[tuple[str, str, float]] = [
    (r"\b(chrome|safari|firefox|browser|open tab|https?://)\b", "codex", 0.8),
    (r"\b(figma|design system|style (the|this)|ui mock)\b", "codex", 0.75),
    (r"\b(refactor|across files|multi[- ]file|rename (.*) across)\b", "claude_code", 0.85),
    (r"\b(write tests?|test plan|debug|stack trace)\b", "claude_code", 0.8),
    (r"\b(latest|news|price of|@[A-Za-z0-9_]+|trending)\b", "grok", 0.75),
    (r"\b(offline|private|don'?t leave my machine|local only)\b", "local_hermes", 0.85),
]

@dataclass
class Router:
    extra_rules: list[tuple[str, str, float]] = field(default_factory=list)
    default_backend: str = "hermes"
    default_confidence: float = 0.5

    def __post_init__(self):
        self._compiled = [(re.compile(p, re.I), b, c)
                          for p, b, c in (list(self.extra_rules) + DEFAULT_RULES)]

    def pick(self, prompt: str) -> tuple[str, float]:
        best: tuple[str, float] | None = None
        for pat, backend, conf in self._compiled:
            if pat.search(prompt):
                if best is None or conf > best[1]:
                    best = (backend, conf)
        return best if best else (self.default_backend, self.default_confidence)
