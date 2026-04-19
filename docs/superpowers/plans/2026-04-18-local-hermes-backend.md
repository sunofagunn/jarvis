# Local Hermes MLX Backend — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `LocalHermesBackend` stub with a real MLX-backed local inference wrapper around Hermes-4. Weights load lazily on first call; never on import.

**Architecture:** One file rewritten, one test file added, stub test updated to empty `STUBS` (all five backends now real).

**Tech Stack:** Python 3.11. Real path uses `mlx-lm` (optional via `[mlx]` extra). Test path injects a `generate: Callable[[str], str]` seam.

---

## Task 1: Wire the real Local Hermes backend

**Files:**
- Modify: `src/jarvis/orchestrator/backends/local_hermes.py`
- Create: `tests/orchestrator/test_local_hermes_backend.py`
- Modify: `tests/orchestrator/test_backends_stub.py` — `STUBS` becomes `[]`; add `test_local_hermes_is_no_longer_a_stub`; remove the now-unused stub raises parametrized test.

- [ ] **Step 1: Write backend test**

```python
# tests/orchestrator/test_local_hermes_backend.py
import os, pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def test_injected_generator_success():
    calls = []
    def gen(prompt: str) -> str:
        calls.append(prompt)
        return "local reply"
    b = LocalHermesBackend(generate=gen)
    r = b.run(_req(task="hello"))
    assert r.ok is True and r.output == "local reply"
    assert "hello" in calls[0]

def test_injected_generator_exception_fails_gracefully():
    def gen(prompt: str) -> str:
        raise RuntimeError("out of memory")
    b = LocalHermesBackend(generate=gen)
    r = b.run(_req())
    assert r.ok is False and "out of memory" in (r.reason or "")

def test_empty_output_is_failure():
    b = LocalHermesBackend(generate=lambda p: "")
    r = b.run(_req())
    assert r.ok is False and "empty" in (r.reason or "").lower()

def test_context_and_skills_in_prompt():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def gen(prompt: str) -> str:
        captured["prompt"] = prompt
        return "ok"
    b = LocalHermesBackend(generate=gen)
    req = AgentRequest(
        task="private summary please",
        context=[Recall(fact=Fact(text="user is in Bangalore", kind="fact"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="summarize", description="summarizes text",
                          triggers=["summary"])],
        task_id="t1",
    )
    b.run(req)
    assert "summarize" in captured["prompt"]
    assert "Bangalore" in captured["prompt"]
    assert "private summary please" in captured["prompt"]

def test_default_generate_gated_without_live(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = LocalHermesBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value).lower()
    assert "jarvis_live" in msg or "mlx" in msg

def test_default_generate_without_mlx_raises_helpfully(monkeypatch):
    """With JARVIS_LIVE=1 but mlx_lm not importable, raise a helpful NotImplementedError
    that tells the user to install the [mlx] extra."""
    monkeypatch.setenv("JARVIS_LIVE", "1")
    b = LocalHermesBackend(_mlx_available=False)
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value).lower()
    assert "mlx" in msg and ("install" in msg or "pip install" in msg)

def test_max_tokens_respected():
    """If the injected generator accepts **kwargs, max_tokens should be forwarded."""
    seen = {}
    def gen(prompt: str, *, max_tokens: int | None = None) -> str:
        seen["mt"] = max_tokens
        return "x"
    b = LocalHermesBackend(generate=gen, max_tokens=64)
    b.run(_req())
    assert seen["mt"] == 64

@pytest.mark.live
def test_live_smoke_local_hermes():
    if os.environ.get("JARVIS_LIVE") != "1":
        pytest.skip("JARVIS_LIVE not set")
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        pytest.skip("mlx-lm not installed (pip install -e '.[mlx]')")
    b = LocalHermesBackend()
    r = b.run(_req(task="Reply with just the word: pong"))
    assert r.ok, r.reason
    assert "pong" in r.output.lower()
```

- [ ] **Step 2: Rewrite `backends/local_hermes.py`**

```python
# src/jarvis/orchestrator/backends/local_hermes.py
from __future__ import annotations
import inspect, os, time
from typing import Callable
from jarvis.orchestrator.agent import AgentRequest, AgentResult

Generate = Callable[..., str]

_DEFAULT_MODEL = "NousResearch/Hermes-4-35B-A3B"

def _try_import_mlx() -> bool:
    try:
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False

class LocalHermesBackend:
    """Real local Hermes-4 (MLX) backend.

    - `generate`: injectable `(prompt) -> str` (sync). Tests pass fakes.
    - Default path lazy-loads `mlx-lm` and the Hermes-4 weights on first call.
      Gated by JARVIS_LIVE=1 AND mlx-lm installed; both checks produce
      actionable NotImplementedError messages when missing.
    - `max_tokens`: forwarded to generators that accept it via kwargs.
    """

    name = "local_hermes"
    capabilities = frozenset({"offline", "private", "chat"})

    def __init__(
        self, *,
        model: str = _DEFAULT_MODEL,
        max_tokens: int = 1024,
        generate: Generate | None = None,
        _mlx_available: bool | None = None,
    ):
        self.model_name = model
        self.max_tokens = max_tokens
        self._custom_generate = generate
        self._mlx_available = _mlx_available if _mlx_available is not None else _try_import_mlx()
        self._loaded_model = None
        self._loaded_tokenizer = None

    def _compose_prompt(self, req: AgentRequest) -> str:
        parts: list[str] = []
        if req.skills:
            lines = ["Relevant skills:"]
            for s in req.skills:
                lines.append(f"- {s.name}: {s.description}")
            parts.append("\n".join(lines))
        if req.context:
            lines = ["Context:"]
            for r in req.context[:6]:
                lines.append(f"- ({r.fact.kind}) {r.fact.text}")
            parts.append("\n".join(lines))
        parts.append(req.task)
        return "\n\n".join(parts)

    def _default_generate(self, prompt: str, *, max_tokens: int | None = None) -> str:
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "LocalHermesBackend default generator is gated. Set JARVIS_LIVE=1 "
                "and install the MLX extra (pip install -e '.[mlx]') to run Hermes-4 "
                "locally, or inject generate= for tests."
            )
        if not self._mlx_available:
            raise NotImplementedError(
                "mlx_lm is not installed. Install it via: pip install -e '.[mlx]' "
                "(brings mlx + mlx-lm into the environment)."
            )
        # Lazy-load the model once per backend instance.
        if self._loaded_model is None:
            import mlx_lm
            model, tokenizer = mlx_lm.load(self.model_name)
            self._loaded_model = model
            self._loaded_tokenizer = tokenizer
        import mlx_lm
        out = mlx_lm.generate(
            self._loaded_model, self._loaded_tokenizer,
            prompt=prompt, max_tokens=max_tokens or self.max_tokens, verbose=False,
        )
        return str(out)

    def _call_generate(self, prompt: str) -> str:
        gen = self._custom_generate or self._default_generate
        # Forward max_tokens if the generator accepts it.
        sig = None
        try:
            sig = inspect.signature(gen)
        except (TypeError, ValueError):
            pass
        kwargs: dict = {}
        if sig is not None:
            params = sig.parameters
            if "max_tokens" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                kwargs["max_tokens"] = self.max_tokens
        return gen(prompt, **kwargs)

    def run(self, req: AgentRequest) -> AgentResult:
        prompt = self._compose_prompt(req)
        t0 = time.perf_counter()
        try:
            out = self._call_generate(prompt)
        except NotImplementedError:
            raise
        except Exception as e:
            return AgentResult(ok=False, reason=f"{type(e).__name__}: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if not isinstance(out, str) or not out.strip():
            return AgentResult(ok=False, reason="empty output from local model",
                               latency_ms=latency_ms)
        return AgentResult(
            ok=True, output=out.strip(),
            used_tools=[f"local_hermes:{self.model_name}"],
            latency_ms=latency_ms,
        )
```

- [ ] **Step 3: Update stub test**

All five backends are now real. `STUBS` becomes empty; the parametrized stub-raises test is no longer applicable and should be removed. `ALL` covers name/caps for all 5. Add gate test for local_hermes.

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend

ALL = [HermesBackend, LocalHermesBackend,
       ClaudeCodeBackend, CodexBackend, GrokBackend]

@pytest.mark.parametrize("cls", ALL)
def test_backend_has_name_and_caps(cls):
    b = cls()
    assert isinstance(b.name, str) and b.name
    assert len(b.capabilities) > 0

def test_claude_code_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        ClaudeCodeBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_codex_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        CodexBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_grok_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        GrokBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "XAI_API_KEY" in str(exc.value)

def test_hermes_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        HermesBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    msg = str(exc.value).lower()
    assert "jarvis_live" in msg or "hermes" in msg

def test_local_hermes_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    with pytest.raises(NotImplementedError) as exc:
        LocalHermesBackend().run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    msg = str(exc.value).lower()
    assert "jarvis_live" in msg or "mlx" in msg
```

- [ ] **Step 4: Run**

- `pytest tests/orchestrator/test_local_hermes_backend.py -v -m "not live"` — expect 7 passed, 1 deselected.
- `pytest tests/orchestrator/test_backends_stub.py -v` — expect 5 + 5 = 10 passed.
- `pytest -q -m "not live"` — expect **194 passed** (187 + 7 new local_hermes tests).

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/backends/local_hermes.py tests/orchestrator/test_local_hermes_backend.py tests/orchestrator/test_backends_stub.py
git commit -m "feat(orchestrator/backends): real local Hermes MLX backend — all 5 backends now live"
```

---

## Self-review

- Coverage: injected happy path ✓, exception path ✓, empty output ✓, context+skills ✓, JARVIS_LIVE gate ✓, mlx-missing gate ✓, max_tokens forwarding ✓, live smoke with double skip ✓.
- No placeholders.
- The `_call_generate` introspection lets the seam accept either `gen(prompt)` or `gen(prompt, max_tokens=N)` — tests cover both shapes.
- Lazy model load: `_loaded_model is None` guard prevents repeated weight loading across calls on the same instance.
