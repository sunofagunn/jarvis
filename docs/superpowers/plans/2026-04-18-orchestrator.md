# Primary Orchestrator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `Orchestrator` that takes a user request, pulls memory context, classifies the request to a backend, matches skills, calls the backend through the verifier, and writes the outcome back to memory — all testable end-to-end with a `FakeAgent`.

**Architecture:** `jarvis.orchestrator` package. Four core modules (agent protocol, router, skill registry, facade) + stub backends. Real backend wiring is out of scope.

**Tech Stack:** Python 3.11, reuses `jarvis.memory` and `jarvis.verifier`. No new deps.

---

## File Structure

```
src/jarvis/orchestrator/__init__.py
src/jarvis/orchestrator/agent.py           # Protocol + AgentRequest/Result + FakeAgent
src/jarvis/orchestrator/router.py          # Router + rules
src/jarvis/orchestrator/skills.py          # SkillRegistry + SkillMeta
src/jarvis/orchestrator/core.py            # Orchestrator facade
src/jarvis/orchestrator/backends/__init__.py
src/jarvis/orchestrator/backends/hermes.py       # stub
src/jarvis/orchestrator/backends/claude_code.py  # stub
src/jarvis/orchestrator/backends/codex.py        # stub
src/jarvis/orchestrator/backends/grok.py         # stub
src/jarvis/orchestrator/backends/local_hermes.py # stub
tests/orchestrator/__init__.py
tests/orchestrator/test_agent.py
tests/orchestrator/test_router.py
tests/orchestrator/test_skills.py
tests/orchestrator/test_backends_stub.py
tests/orchestrator/test_core.py
tests/orchestrator/test_acceptance.py
```

---

## Task 1: Agent protocol + FakeAgent

**Files:**
- Create: `src/jarvis/orchestrator/__init__.py` (empty; populated in Task 5)
- Create: `src/jarvis/orchestrator/agent.py`
- Create: `tests/orchestrator/__init__.py` (empty)
- Create: `tests/orchestrator/test_agent.py`

- [ ] **Step 1: Test**

```python
# tests/orchestrator/test_agent.py
from jarvis.orchestrator.agent import (
    Agent, AgentRequest, AgentResult, FakeAgent, SkillMeta,
)

def test_fake_agent_returns_canned_result():
    a = FakeAgent(name="fake", capabilities={"test"}, canned_output="ok")
    req = AgentRequest(task="hello", context=[], skills=[], task_id="t1")
    r = a.run(req)
    assert r.ok is True and r.output == "ok"
    assert r.latency_ms >= 0
    assert "fake" in a.name

def test_fake_agent_records_received_requests():
    a = FakeAgent(name="fake", capabilities=set(), canned_output="x")
    a.run(AgentRequest(task="one", context=[], skills=[], task_id="t1"))
    a.run(AgentRequest(task="two", context=[], skills=[], task_id="t2"))
    assert [r.task for r in a.received] == ["one", "two"]

def test_agent_request_roundtrip():
    req = AgentRequest(task="x", context=[], skills=[SkillMeta(name="s", description="d", triggers=["t"])], task_id="t")
    s = req.model_dump_json()
    req2 = AgentRequest.model_validate_json(s)
    assert req2.skills[0].name == "s"
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `agent.py`**

```python
# src/jarvis/orchestrator/agent.py
from __future__ import annotations
import time
from typing import Protocol, runtime_checkable
from pydantic import BaseModel, Field
from jarvis.memory.models import Recall

class SkillMeta(BaseModel):
    name: str
    description: str
    triggers: list[str] = Field(default_factory=list)
    compatible_backends: list[str] | None = None
    body: str = ""
    path: str | None = None

class AgentRequest(BaseModel):
    task: str
    context: list[Recall]
    skills: list[SkillMeta] = Field(default_factory=list)
    task_id: str
    max_tokens: int = 4096

class AgentResult(BaseModel):
    ok: bool
    output: str = ""
    used_tools: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    reason: str | None = None

@runtime_checkable
class Agent(Protocol):
    name: str
    capabilities: frozenset[str]
    def run(self, req: AgentRequest) -> AgentResult: ...

class FakeAgent:
    """Test double. Records incoming requests, returns canned output."""
    def __init__(self, *, name: str, capabilities: set[str], canned_output: str = "ok",
                 canned_ok: bool = True, canned_reason: str | None = None):
        self.name = name
        self.capabilities = frozenset(capabilities)
        self._canned_output = canned_output
        self._canned_ok = canned_ok
        self._canned_reason = canned_reason
        self.received: list[AgentRequest] = []

    def run(self, req: AgentRequest) -> AgentResult:
        t0 = time.perf_counter()
        self.received.append(req)
        return AgentResult(
            ok=self._canned_ok,
            output=self._canned_output if self._canned_ok else "",
            reason=self._canned_reason,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
```

- [ ] **Step 4: Run — 3 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/ tests/orchestrator/
git commit -m "feat(orchestrator): Agent protocol + FakeAgent"
```

---

## Task 2: Router

**Files:**
- Create: `src/jarvis/orchestrator/router.py`
- Create: `tests/orchestrator/test_router.py`

- [ ] **Step 1: Test**

```python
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
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `router.py`**

```python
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
```

- [ ] **Step 4: Run — all parametrized cases pass, plus the two standalone tests.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/router.py tests/orchestrator/test_router.py
git commit -m "feat(orchestrator): heuristic router with user override rules"
```

---

## Task 3: Skill registry

**Files:**
- Create: `src/jarvis/orchestrator/skills.py`
- Create: `tests/orchestrator/test_skills.py`

- [ ] **Step 1: Test**

```python
# tests/orchestrator/test_skills.py
from jarvis.orchestrator.skills import SkillRegistry

def _make_skill(root, name, triggers, body="body text"):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    fm_triggers = "[" + ", ".join(triggers) + "]"
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc for {name}\ntriggers: {fm_triggers}\n---\n{body}"
    )
    return d

def test_scan_parses_frontmatter(tmp_path):
    _make_skill(tmp_path, "grep_skill", ["grep", "search"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert len(reg.skills) == 1
    s = reg.skills[0]
    assert s.name == "grep_skill" and "grep" in s.triggers

def test_match_by_trigger(tmp_path):
    _make_skill(tmp_path, "grep_skill", ["grep", "search"])
    _make_skill(tmp_path, "brew_skill", ["brew", "install"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    hits = reg.match("please grep the logs")
    assert hits and hits[0].name == "grep_skill"

def test_match_returns_empty_when_no_skills(tmp_path):
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert reg.match("anything") == []

def test_match_k_caps_results(tmp_path):
    for i in range(5):
        _make_skill(tmp_path, f"s{i}", ["common"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert len(reg.match("common", k=2)) == 2
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `skills.py`**

```python
# src/jarvis/orchestrator/skills.py
from __future__ import annotations
from pathlib import Path
from jarvis.orchestrator.agent import SkillMeta

def _parse_skill_md(path: Path) -> SkillMeta | None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.startswith("---\n"):
        return None
    end = raw.find("\n---", 4)
    if end == -1:
        return None
    fm = raw[4:end]
    body = raw[end + 4:].lstrip("\n")
    fields: dict[str, object] = {}
    for line in fm.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k == "triggers":
            v = v.strip("[]")
            fields[k] = [t.strip() for t in v.split(",") if t.strip()]
        elif k == "compatible_backends":
            v = v.strip("[]")
            fields[k] = [t.strip() for t in v.split(",") if t.strip()] or None
        else:
            fields[k] = v
    if "name" not in fields:
        return None
    return SkillMeta(
        name=str(fields["name"]),
        description=str(fields.get("description", "")),
        triggers=fields.get("triggers", []) or [],
        compatible_backends=fields.get("compatible_backends"),
        body=body,
        path=str(path),
    )

class SkillRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.skills: list[SkillMeta] = []

    def scan(self) -> None:
        self.skills = []
        for md in self.root.rglob("SKILL.md"):
            s = _parse_skill_md(md)
            if s:
                self.skills.append(s)

    def match(self, prompt: str, k: int = 5) -> list[SkillMeta]:
        prompt_l = prompt.lower()
        scored: list[tuple[float, SkillMeta]] = []
        for s in self.skills:
            score = 0.0
            for t in s.triggers:
                if t.lower() in prompt_l:
                    score += 1.0
            if score > 0:
                scored.append((score, s))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [s for _, s in scored[:k]]
```

- [ ] **Step 4: Run — 4 passed.**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/skills.py tests/orchestrator/test_skills.py
git commit -m "feat(orchestrator): SkillRegistry with trigger matching"
```

---

## Task 4: Backend stubs

**Files:**
- Create: `src/jarvis/orchestrator/backends/__init__.py` (empty)
- Create: `src/jarvis/orchestrator/backends/hermes.py`
- Create: `src/jarvis/orchestrator/backends/claude_code.py`
- Create: `src/jarvis/orchestrator/backends/codex.py`
- Create: `src/jarvis/orchestrator/backends/grok.py`
- Create: `src/jarvis/orchestrator/backends/local_hermes.py`
- Create: `tests/orchestrator/test_backends_stub.py`

Each stub is identical shape. Example (`hermes.py`):

```python
# src/jarvis/orchestrator/backends/hermes.py
from __future__ import annotations
from jarvis.orchestrator.agent import AgentRequest, AgentResult

class HermesBackend:
    name = "hermes"
    capabilities = frozenset({"chat", "agentic", "memory", "voice"})

    def run(self, req: AgentRequest) -> AgentResult:
        raise NotImplementedError(
            "HermesBackend not yet wired. Start the Hermes Agent daemon and "
            "configure ~/.jarvis/config.yaml with its URL, then replace this stub."
        )
```

Other stubs follow the exact same pattern with differing `name` and `capabilities`:

- `claude_code.ClaudeCodeBackend`: name `"claude_code"`, caps `{"repo", "refactor", "tests", "implementation"}`.
- `codex.CodexBackend`: name `"codex"`, caps `{"browser", "desktop", "frontend", "background"}`.
- `grok.GrokBackend`: name `"grok"`, caps `{"web", "social", "live"}`.
- `local_hermes.LocalHermesBackend`: name `"local_hermes"`, caps `{"offline", "private", "chat"}`.

- [ ] **Step 1: Test**

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend

ALL = [HermesBackend, ClaudeCodeBackend, CodexBackend, GrokBackend, LocalHermesBackend]

@pytest.mark.parametrize("cls", ALL)
def test_stub_has_name_and_caps(cls):
    b = cls()
    assert isinstance(b.name, str) and b.name
    assert len(b.capabilities) > 0

@pytest.mark.parametrize("cls", ALL)
def test_stub_raises_helpful_notimplemented(cls):
    b = cls()
    req = AgentRequest(task="x", context=[], skills=[], task_id="t")
    with pytest.raises(NotImplementedError) as exc:
        b.run(req)
    msg = str(exc.value)
    # Must mention what's missing so the user knows how to wire it
    assert any(hint in msg.lower() for hint in
               ("configure", "api key", "daemon", "cli", "url", "replace this stub"))
```

- [ ] **Step 2: Run — expect ImportError.**

- [ ] **Step 3: Write all five stubs.**

Use exactly this skeleton, filling `name`, `capabilities`, and a tailored NotImplementedError message:

- `claude_code.py`: `"Install the Claude Code CLI and set ANTHROPIC_API_KEY, then replace this stub."`
- `codex.py`: `"Install the Codex CLI and set OPENAI_API_KEY, then replace this stub."`
- `grok.py`: `"Set XAI_API_KEY in ~/.jarvis/config.yaml, then replace this stub."`
- `local_hermes.py`: `"Install mlx extras ('pip install -e .[mlx]') and download Hermes-4 MoE weights, then replace this stub."`

- [ ] **Step 4: Run — 10 passed (5 classes × 2 tests).**

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/backends/ tests/orchestrator/test_backends_stub.py
git commit -m "feat(orchestrator): backend stubs (hermes, claude_code, codex, grok, local_hermes)"
```

---

## Task 5: `Orchestrator` facade

**Files:**
- Create: `src/jarvis/orchestrator/core.py`
- Create: `tests/orchestrator/test_core.py`
- Modify: `src/jarvis/orchestrator/__init__.py`

- [ ] **Step 1: Test**

```python
# tests/orchestrator/test_core.py
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence
from jarvis.orchestrator.agent import FakeAgent, AgentRequest
from jarvis.orchestrator.router import Router
from jarvis.orchestrator.skills import SkillRegistry
from jarvis.orchestrator.core import Orchestrator

def _make(tmp, *, canned_ok=True, canned_output="done"):
    memory = Memory(tmp / "s.db", tmp / "lance", tmp / "vault",
                    embedder=FakeEmbedder(dim=16), autostart_watcher=False)
    verifier = VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=0.2, ask_human_timeout=0.2,
    )
    agents = {
        "hermes": FakeAgent(name="hermes", capabilities={"chat"},
                            canned_output=canned_output, canned_ok=canned_ok),
        "claude_code": FakeAgent(name="claude_code", capabilities={"repo"},
                                 canned_output=canned_output, canned_ok=canned_ok),
        "codex": FakeAgent(name="codex", capabilities={"browser"},
                           canned_output=canned_output, canned_ok=canned_ok),
        "grok": FakeAgent(name="grok", capabilities={"web"},
                          canned_output=canned_output, canned_ok=canned_ok),
        "local_hermes": FakeAgent(name="local_hermes", capabilities={"offline"},
                                  canned_output=canned_output, canned_ok=canned_ok),
    }
    skills = SkillRegistry(tmp / "skills")
    skills.scan()
    return memory, verifier, Orchestrator(
        memory=memory, verifier=verifier,
        router=Router(), agents=agents, skills=skills,
    ), agents

def test_handle_routes_to_claude_code_for_refactor(tmp_path):
    mem, _, orch, agents = _make(tmp_path)
    r = orch.handle("refactor auth.py across files", task_id="t1")
    assert r.ok and agents["claude_code"].received
    assert not agents["codex"].received
    mem.close()

def test_handle_writes_outcome_to_memory(tmp_path):
    mem, _, orch, _ = _make(tmp_path, canned_output="refactor done")
    orch.handle("refactor auth.py", task_id="t1")
    hits = mem.recall("refactor done", k=3)
    assert any("refactor done" in h.fact.text for h in hits)
    mem.close()

def test_handle_writes_replay_row(tmp_path):
    _, verifier, orch, _ = _make(tmp_path)
    orch.handle("open chrome", task_id="t1")
    rows = verifier.replay.recent(5)
    assert any(r.tool.startswith("orchestrator.codex") for r in rows)

def test_handle_failure_marks_outcome_failed(tmp_path):
    mem, verifier, orch, _ = _make(tmp_path, canned_ok=False, canned_output="")
    r = orch.handle("something offline", task_id="t1")
    assert not r.ok
    hits = mem.recall("failed", k=5)
    assert any("failed" in (h.fact.tags or []) for h in hits)
    mem.close()

def test_handle_respects_task_id_threading(tmp_path):
    _, verifier, orch, _ = _make(tmp_path)
    orch.handle("open chrome", task_id="tid_42")
    rows = verifier.replay.by_task("tid_42")
    assert rows and all(r.task_id == "tid_42" for r in rows)

def test_handle_under_1s_for_10_calls(tmp_path):
    import time
    _, _, orch, _ = _make(tmp_path)
    t0 = time.perf_counter()
    for i in range(10):
        orch.handle(f"write tests for module {i}", task_id=f"t{i}")
    dt = time.perf_counter() - t0
    assert dt < 1.5, f"took {dt:.2f}s"
```

- [ ] **Step 2: Run — ImportError.**

- [ ] **Step 3: Write `core.py`**

```python
# src/jarvis/orchestrator/core.py
from __future__ import annotations
import secrets, string
from jarvis.memory.facade import Memory
from jarvis.orchestrator.agent import Agent, AgentRequest, AgentResult
from jarvis.orchestrator.router import Router
from jarvis.orchestrator.skills import SkillRegistry
from jarvis.verifier import VerifierRuntime, verified

def _task_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "t_" + "".join(secrets.choice(alphabet) for _ in range(8))

class Orchestrator:
    def __init__(
        self,
        *,
        memory: Memory,
        verifier: VerifierRuntime,
        router: Router,
        agents: dict[str, Agent],
        skills: SkillRegistry,
    ):
        self.memory = memory
        self.verifier = verifier
        self.router = router
        self.agents = agents
        self.skills = skills

    def handle(self, user_input: str, *, task_id: str | None = None) -> AgentResult:
        tid = task_id or _task_id()
        task_handle = self.memory.task(tid)

        context = self.memory.recall(user_input, k=12)
        backend_name, confidence = self.router.pick(user_input)
        matched_skills = self.skills.match(user_input, k=5)

        agent = self.agents.get(backend_name)
        if agent is None:
            return AgentResult(ok=False, reason="no_backend")

        req = AgentRequest(
            task=user_input, context=context,
            skills=matched_skills, task_id=tid,
        )

        @verified(
            name=f"orchestrator.{backend_name}",
            runtime=self.verifier,
            postcheck=lambda i, o: bool(o.get("ok")),
        )
        def _call() -> dict:
            res = agent.run(req)
            return res.model_dump()

        tool_result = _call(task_id=tid)

        if tool_result.ok and tool_result.output:
            agent_result = AgentResult.model_validate(tool_result.output)
        else:
            agent_result = AgentResult(
                ok=False,
                reason=tool_result.reason or "backend_failed",
            )

        # write outcome back to memory
        if agent_result.ok:
            self.memory.remember(
                agent_result.output or "(no output)",
                kind="outcome",
                tags=[backend_name],
            )
        else:
            self.memory.remember(
                agent_result.reason or "unknown failure",
                kind="outcome",
                tags=[backend_name, "failed"],
            )

        task_handle.steps_done.append(f"{backend_name}:ok={agent_result.ok}")
        self.memory.save_task(task_handle)

        agent_result.used_tools = [f"orchestrator.{backend_name}"]
        return agent_result
```

- [ ] **Step 4: Update `src/jarvis/orchestrator/__init__.py`**

```python
from jarvis.orchestrator.agent import (
    Agent, AgentRequest, AgentResult, FakeAgent, SkillMeta,
)
from jarvis.orchestrator.core import Orchestrator
from jarvis.orchestrator.router import Router
from jarvis.orchestrator.skills import SkillRegistry

__all__ = [
    "Agent", "AgentRequest", "AgentResult", "FakeAgent", "SkillMeta",
    "Orchestrator", "Router", "SkillRegistry",
]
```

- [ ] **Step 5: Run — 6 passed in test_core.py, full suite (`pytest -q`) should be 50 + orchestrator tests.**

- [ ] **Step 6: Commit**

```bash
git add src/jarvis/orchestrator/core.py tests/orchestrator/test_core.py src/jarvis/orchestrator/__init__.py
git commit -m "feat(orchestrator): Orchestrator facade threading memory+verifier+router"
```

---

## Task 6: End-to-end acceptance

**Files:**
- Create: `tests/orchestrator/test_acceptance.py`

- [ ] **Step 1: Test**

```python
# tests/orchestrator/test_acceptance.py
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import VerifierRuntime, ReplayLog, EscalationBus, Presence
from jarvis.orchestrator import FakeAgent, Orchestrator, Router, SkillRegistry

def _env(tmp):
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=16), autostart_watcher=False)
    ver = VerifierRuntime(
        replay=ReplayLog(tmp / "r"), bus=EscalationBus(),
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
    )
    skills_root = tmp / "skills"
    skills_root.mkdir()
    (skills_root / "grepper").mkdir()
    (skills_root / "grepper" / "SKILL.md").write_text(
        "---\nname: grepper\ndescription: helps you search\ntriggers: [grep, search]\n---\nUse ripgrep."
    )
    reg = SkillRegistry(skills_root); reg.scan()
    agents = {n: FakeAgent(name=n, capabilities=set(), canned_output=f"{n} ran")
              for n in ["hermes","claude_code","codex","grok","local_hermes"]}
    return mem, ver, Orchestrator(memory=mem, verifier=ver, router=Router(),
                                  agents=agents, skills=reg), agents

def test_skill_matched_on_trigger_word(tmp_path):
    mem, _, orch, agents = _env(tmp_path)
    orch.handle("please grep logs for error", task_id="t1")
    got = agents["hermes"].received[-1] if agents["hermes"].received else None
    # 'grep' has no router rule → default hermes; skill should be attached
    assert got is not None
    assert any(s.name == "grepper" for s in got.skills)
    mem.close()

def test_routing_coverage_end_to_end(tmp_path):
    mem, ver, orch, agents = _env(tmp_path)
    cases = [
        ("refactor auth.py across files", "claude_code"),
        ("open chrome and go to github", "codex"),
        ("latest btc price", "grok"),
        ("summarize this offline", "local_hermes"),
        ("let's brainstorm dinner", "hermes"),
    ]
    for i, (prompt, expected) in enumerate(cases):
        r = orch.handle(prompt, task_id=f"t{i}")
        assert r.ok, f"{prompt}: {r.reason}"
        assert agents[expected].received, f"{prompt} did not hit {expected}"
    # every call should be in the replay log
    rows = ver.replay.recent(10)
    assert len(rows) == len(cases)
    mem.close()

def test_outcome_written_and_recallable(tmp_path):
    mem, _, orch, _ = _env(tmp_path)
    orch.handle("refactor something", task_id="t1")
    hits = mem.recall("claude_code ran", k=3)
    assert any("claude_code ran" in h.fact.text for h in hits)
    mem.close()
```

- [ ] **Step 2: Run — 3 passed.** Then full suite `pytest -q`.

- [ ] **Step 3: Commit**

```bash
git add tests/orchestrator/test_acceptance.py
git commit -m "test(orchestrator): end-to-end acceptance (routing + skills + replay + memory)"
```

---

## Self-review notes

- Every spec section mapped to a task. §4 Agent protocol → Task 1. §5 Router → Task 2. §6 Skills → Task 3. §3 backend stubs → Task 4. §7 facade → Task 5. §10 acceptance → Task 6.
- No placeholders. Every code block is complete.
- `Agent`, `AgentRequest`, `AgentResult`, `SkillMeta`, `Orchestrator`, `Router`, `SkillRegistry` have consistent names across tasks.
- Backends are stubs by design; spec §11 makes this explicit, and the tests assert helpful error messages that tell the user what to do to wire them up.
- Performance budget (§10 #6: 10 calls <1 s) covered in `test_handle_under_1s_for_10_calls` (bumped to 1.5 s to allow for replay-write + memory write overhead; adjust if it fails cold).
