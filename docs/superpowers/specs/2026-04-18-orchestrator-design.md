# Primary Orchestrator — Design Spec

**Date:** 2026-04-18
**Parent:** `2026-04-18-jarvis-master-architecture.md`
**Depends on:** `2026-04-18-memory-layer-design.md`, `2026-04-18-verifier-replay-design.md`
**Status:** Draft for user review

## 1. Purpose

Build the brain that receives a request, pulls relevant memory, classifies which model/agent backend should handle it, loads any matching skills, runs the request through the backend, threads everything through the verifier, and writes outcomes back to memory.

Hermes Agent is the *intended* always-on runtime for persistent sessions and the learning loop — but this subsystem wraps it behind a thin `Agent` protocol so we (a) can swap it if its 0.x API shifts and (b) can unit-test the orchestrator with fakes without a live Hermes daemon.

## 2. Non-goals

- Actually implementing the Hermes/Claude/Codex/Grok backends in this subsystem. Those are adapters — stubbed here, wired in a follow-up once you have each service running locally.
- Streaming tokens. v1 is request/response; streaming is added when the HUD needs it.
- Multi-tenant session management. One user, one process.

## 3. Components

```
┌──────────────────────── Orchestrator ────────────────────────────┐
│                                                                   │
│   request ──► Router ──► Skill matcher ──► Agent backend          │
│                  │              │                  │              │
│                  ▼              ▼                  ▼              │
│              (classifier)  (matching skills) (Hermes/Claude/      │
│                                               Codex/Grok/local)   │
│                                                                   │
│   every external call wrapped by @verified                        │
│   memory context threaded in; outcomes written back               │
└───────────────────────────────────────────────────────────────────┘
```

Four modules under `jarvis.orchestrator`:

| Module | Responsibility |
|---|---|
| `agent.py` | `Agent` Protocol + `AgentRequest` / `AgentResult` + `FakeAgent` for tests |
| `router.py` | Heuristic classifier picking backend by task features |
| `skills.py` | Skill registry — loads markdown skill files, matches to requests |
| `core.py` | `Orchestrator` facade: memory + verifier + router + agent + skill glue |

Plus stub backends under `jarvis.orchestrator.backends/` — not wired to real services yet:

- `hermes.py` — `HermesBackend` (talks to local Hermes Agent HTTP API; stubbed)
- `claude_code.py` — `ClaudeCodeBackend` (shells out to `claude` CLI; stubbed)
- `codex.py` — `CodexBackend` (shells out to `codex` CLI; stubbed)
- `grok.py` — `GrokBackend` (HTTP to xAI API; stubbed)
- `local_hermes.py` — `LocalHermesBackend` (MLX inference; stubbed)

Every backend implements the same `Agent` Protocol. Stubs raise `NotImplementedError` in `run()` but have enough shape that the orchestrator can be tested against `FakeAgent` and the real ones plug in later.

## 4. `Agent` Protocol

```python
class Agent(Protocol):
    name: str
    capabilities: frozenset[str]  # e.g. {"repo", "browser", "desktop", "web", "vision"}

    def run(self, req: AgentRequest) -> AgentResult: ...

class AgentRequest(BaseModel):
    task: str
    context: list[Recall]                 # from Memory.recall
    skills: list[SkillMeta] = []          # matched skills
    task_id: str                          # for replay log
    max_tokens: int = 4096

class AgentResult(BaseModel):
    ok: bool
    output: str
    used_tools: list[str] = []
    latency_ms: int
    reason: str | None = None              # for ok=False
```

## 5. Router

Heuristic-first, LLM-fallback-never-in-v1 (keeps everything local and fast). Rules, evaluated top-to-bottom:

| If request matches … | Route to |
|---|---|
| `"browser"` / `"chrome"` / `"open tab"` / URLs | `codex` (computer-use backend) |
| `"figma"` / `"design"` / frontend styling verbs | `codex` |
| Multi-file refactor signals: `"refactor"`, `"across files"`, path globs | `claude_code` |
| `"write tests"`, `"test plan"`, `"debug"` | `claude_code` |
| `"latest"`, `"news"`, `"price"`, `"@username"` (X handle) | `grok` |
| `"offline"`, `"private"`, `"don't leave my machine"` | `local_hermes` |
| Everything else (conversational / agentic loop / memory-heavy) | `hermes` |

Router returns the chosen backend name plus a confidence score. On tie, defaults to `hermes`. Config file `~/.jarvis/router.yaml` can add/override rules.

## 6. Skill registry

- Root: `~/.jarvis/skills/` (configurable).
- Each skill is a directory with at minimum `SKILL.md` containing YAML frontmatter + body.
- Frontmatter: `name`, `description`, `triggers` (list of keywords), `compatible_backends` (optional allowlist).
- At orchestrator init, the registry scans the root, parses frontmatter, and indexes skills in LanceDB (via the memory layer's semantic store, collection `skills_index`).
- At request time, `skills.match(req.task) -> list[SkillMeta]` returns the top-k by hybrid score (trigger-keyword boost + semantic recall).
- Skills are not *executed* by the orchestrator — they're metadata + body prose passed to the backend (which may inline their instructions into its own prompt, same shape as Claude Code's skill loading).

## 7. `Orchestrator` facade

```python
class Orchestrator:
    def __init__(self, memory: Memory, verifier: VerifierRuntime,
                 router: Router, agents: dict[str, Agent],
                 skills: SkillRegistry):
        ...

    def handle(self, user_input: str, *, task_id: str | None = None) -> AgentResult:
        ...
```

`handle()` runs:

1. Open/create the short-term task handle via `memory.task(task_id)`.
2. `context = memory.recall(user_input, k=12)`.
3. `backend_name, confidence = router.pick(user_input)`.
4. `matched = skills.match(user_input, k=5)`.
5. Build `AgentRequest(task=user_input, context=context, skills=matched, task_id=task_id)`.
6. Wrap `agents[backend_name].run(req)` in a `@verified` call named `orchestrator.{backend_name}` with postcheck `lambda i, o: o["ok"] is True`.
7. On success: `memory.remember(result.output, kind="outcome", tags=[backend_name])`.
8. On failure: `memory.remember(result.reason or "unknown failure", kind="outcome", tags=[backend_name, "failed"])`.
9. Save updated task handle.
10. Return `AgentResult`.

The whole flow is one transaction from the caller's perspective.

## 8. Isolation & testability

- `Orchestrator` tests use `FakeAgent` (returns a canned result) + in-memory `Memory` (tmp_path) + in-memory `VerifierRuntime` (no ntfy).
- `Router` tests are pure-Python over the rules table.
- `SkillRegistry` tests use a tmp vault of 3 skill dirs.
- Backend stubs are only smoke-tested: "importable" and "raises NotImplementedError with helpful message."

## 9. Failure modes

- **Backend raises / times out** → verifier retry once → ask_human. Orchestrator returns `AgentResult(ok=False, reason="backend_failed")`.
- **No backend matches router rules** → default to `hermes`; if `hermes` isn't registered, return `ok=False reason="no_backend"`.
- **Skill registry scan fails** → orchestrator still works, just without skill matching; emits a HUD warning.
- **Memory unavailable** → orchestrator returns early with `ok=False reason="memory_unavailable"` (we don't run agents blind).

## 10. Acceptance criteria

- `Orchestrator.handle("refactor auth.py")` routes to `claude_code` with confidence ≥ 0.6, calls the fake backend once, appends one replay row, writes one `outcome` fact to memory, returns `ok=True`.
- `Orchestrator.handle("latest price of BTC")` routes to `grok`.
- `Orchestrator.handle("open chrome and go to github")` routes to `codex`.
- `Orchestrator.handle("quick offline question")` routes to `local_hermes`.
- A task_id passed in is the same one written to `tool_calls` and the replay log.
- 10 sequential `handle()` calls with fake agents complete in < 1 s.
- Skill matcher returns a skill whose trigger keyword appears in the request even when semantic score is weak.

## 11. Resolved decisions

- Router is heuristic-only in v1. LLM-as-router is a v2 upgrade if heuristics miss frequently.
- Backends are stubs (raise `NotImplementedError`) — wiring real Hermes/Claude/Codex/Grok is a separate "integrations" task, one per backend, each small.
- Skills live under `~/.jarvis/skills/` (not inside Obsidian) so they can be version-controlled independently of the vault.
- The orchestrator does not stream; it returns the full result. Streaming is a HUD-layer concern (push tokens via the HUD event bus).
