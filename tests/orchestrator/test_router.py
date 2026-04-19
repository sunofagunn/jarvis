# tests/orchestrator/test_router.py
import pytest
from jarvis.orchestrator.router import Router

@pytest.mark.parametrize("prompt,expected", [
    ("open chrome and go to github", "codex"),
    ("refactor auth.py across files", "claude_code"),
    ("write tests for user service", "claude_code"),
    ("latest btc price", "grok"),
    ("quick offline question", "local_hermes"),
    ("what should I cook tonight", "hermes"),  # default
    ("style the button in figma", "codex"),
    ("news about openai today", "grok"),
    ("don't leave my machine — summarize this doc", "local_hermes"),
])
def test_router_routes(prompt, expected):
    r = Router()
    pick, conf = r.pick(prompt)
    assert pick == expected, f"{prompt!r} → {pick} (conf {conf})"
    assert 0.0 <= conf <= 1.0

def test_router_default_confidence_ok():
    r = Router()
    _, conf = r.pick("random conversational message")
    # default fallback shouldn't be zero — some confidence in 'hermes as default'
    assert conf >= 0.3

def test_router_user_overrides():
    r = Router(extra_rules=[(r"slack", "codex", 0.9)])
    assert r.pick("post to slack")[0] == "codex"
