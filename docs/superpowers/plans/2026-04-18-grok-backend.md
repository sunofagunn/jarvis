# Grok Backend — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `GrokBackend` stub with a real HTTP client against the xAI chat-completions API. Injectable `httpx.MockTransport` for tests; `XAI_API_KEY` env var required at live time.

**Architecture:** One file rewritten (`backends/grok.py`), one new test file, existing stub test already handles the pattern.

**Tech Stack:** `httpx` (already in core deps). No new deps.

**xAI API shape:**
- `POST https://api.x.ai/v1/chat/completions`
- Auth: `Authorization: Bearer <XAI_API_KEY>`
- Body: `{"model": "grok-4-latest", "messages": [{"role":"user","content":"…"}], "stream": false}`
- Response: `{"choices":[{"message":{"content":"…"}}], "usage":{…}}`

---

## Task 1: Wire the real Grok backend

**Files:**
- Modify: `src/jarvis/orchestrator/backends/grok.py`
- Create: `tests/orchestrator/test_grok_backend.py`
- Modify: `tests/orchestrator/test_backends_stub.py` — remove `GrokBackend` from `STUBS`; add `test_grok_is_no_longer_a_stub`.

- [ ] **Step 1: Write backend test**

```python
# tests/orchestrator/test_grok_backend.py
import json, os, pytest, httpx
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.grok import GrokBackend

def _req(task="say hi") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def _mock(responder):
    """Build an httpx.Client with a MockTransport around `responder`."""
    def handler(req: httpx.Request) -> httpx.Response:
        return responder(req)
    return httpx.Client(transport=httpx.MockTransport(handler))

def test_success_parses_choice_content():
    captured = {}
    def responder(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization", "")
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "btc is $68k"}}],
            "usage": {"total_tokens": 42},
        })
    b = GrokBackend(api_key="test_key", client=_mock(responder))
    r = b.run(_req(task="latest btc"))
    assert r.ok is True and r.output == "btc is $68k"
    assert "api.x.ai" in captured["url"] and "chat/completions" in captured["url"]
    assert captured["auth"].startswith("Bearer test_key")
    # prompt goes in messages[-1].content
    assert captured["body"]["messages"][-1]["content"].endswith("latest btc")
    assert captured["body"]["stream"] is False

def test_non_200_is_failure():
    def responder(req):
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})
    b = GrokBackend(api_key="bad", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "401" in (r.reason or "") and "invalid api key" in (r.reason or "")

def test_network_error_is_failure():
    def responder(req):
        raise httpx.ConnectError("no route to host")
    b = GrokBackend(api_key="x", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and ("no route" in (r.reason or "").lower()
                              or "connecterror" in (r.reason or "").lower())

def test_empty_choices_is_failure():
    def responder(req):
        return httpx.Response(200, json={"choices": []})
    b = GrokBackend(api_key="x", client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "no choice" in (r.reason or "").lower()

def test_context_and_skills_in_prompt():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def responder(req):
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "ok"}}],
        })
    b = GrokBackend(api_key="x", client=_mock(responder))
    req = AgentRequest(
        task="summarize the news",
        context=[Recall(fact=Fact(text="user in Bangalore", kind="fact"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="news_skill", description="fetches headlines",
                          triggers=["news"])],
        task_id="t1",
    )
    b.run(req)
    last = captured["body"]["messages"][-1]["content"]
    assert "news_skill" in last and "Bangalore" in last and "summarize" in last

def test_default_no_api_key_raises(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    b = GrokBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    msg = str(exc.value)
    assert "XAI_API_KEY" in msg

@pytest.mark.live
def test_live_smoke_grok():
    if not os.environ.get("XAI_API_KEY"):
        pytest.skip("XAI_API_KEY not set")
    b = GrokBackend()
    r = b.run(_req(task="Reply with just the word: pong"))
    assert r.ok, r.reason
    assert "pong" in r.output.lower()
```

- [ ] **Step 2: Rewrite `backends/grok.py`**

```python
# src/jarvis/orchestrator/backends/grok.py
from __future__ import annotations
import os, time
from typing import Any
import httpx
from jarvis.orchestrator.agent import AgentRequest, AgentResult

_DEFAULT_URL = "https://api.x.ai/v1/chat/completions"
_DEFAULT_MODEL = "grok-4-latest"

class GrokBackend:
    """Real xAI Grok backend via /v1/chat/completions.

    - `api_key`: defaults to env var XAI_API_KEY; raises NotImplementedError if missing.
    - `client`: injectable `httpx.Client` (for tests; live uses default).
    - `model`: default 'grok-4-latest'.
    - Safety: responses never drive desktop actions directly — orchestrator routes
      Grok outputs through the verifier before any control.* call fires.
    """

    name = "grok"
    capabilities = frozenset({"web", "social", "live"})

    def __init__(
        self, *,
        api_key: str | None = None,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_URL,
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ):
        self.api_key = api_key or os.environ.get("XAI_API_KEY")
        self.model = model
        self.base_url = base_url
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None

    def _ensure_key(self) -> str:
        if not self.api_key:
            raise NotImplementedError(
                "GrokBackend requires an xAI API key. Set XAI_API_KEY in your env "
                "(or ~/.jarvis/config.yaml) and try again. Tests should inject "
                "client= and api_key= explicitly."
            )
        return self.api_key

    def _compose_content(self, req: AgentRequest) -> str:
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

    def _client_or_default(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self.timeout_s)

    def run(self, req: AgentRequest) -> AgentResult:
        key = self._ensure_key()
        client = self._client_or_default()
        owns_client = self._client is None
        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": self._compose_content(req)},
            ],
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        try:
            try:
                resp = client.post(self.base_url, headers=headers, json=payload)
            except httpx.HTTPError as e:
                return AgentResult(ok=False, reason=f"{type(e).__name__}: {e}",
                                   latency_ms=int((time.perf_counter() - t0) * 1000))
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code != 200:
                try:
                    err = resp.json().get("error", {}).get("message", resp.text)
                except Exception:
                    err = resp.text or ""
                return AgentResult(
                    ok=False,
                    reason=f"{resp.status_code}: {err}".strip(),
                    latency_ms=latency_ms,
                )
            data: dict[str, Any] = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return AgentResult(ok=False, reason="no choices in response",
                                   latency_ms=latency_ms)
            content = choices[0].get("message", {}).get("content", "") or ""
            used = ["grok:chat"]
            usage = data.get("usage") or {}
            if "total_tokens" in usage:
                used.append(f"tokens:{usage['total_tokens']}")
            return AgentResult(ok=True, output=content.strip(),
                               used_tools=used, latency_ms=latency_ms)
        finally:
            if owns_client:
                try:
                    client.close()
                except Exception:
                    pass
```

- [ ] **Step 3: Update stub test**

Remove `GrokBackend` from `STUBS` and add a `test_grok_is_no_longer_a_stub` test. The file should end up with `STUBS = [HermesBackend, LocalHermesBackend]` and `ALL = STUBS + [ClaudeCodeBackend, CodexBackend, GrokBackend]`.

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend

STUBS = [HermesBackend, LocalHermesBackend]
ALL = STUBS + [ClaudeCodeBackend, CodexBackend, GrokBackend]

@pytest.mark.parametrize("cls", ALL)
def test_backend_has_name_and_caps(cls):
    b = cls()
    assert isinstance(b.name, str) and b.name
    assert len(b.capabilities) > 0

@pytest.mark.parametrize("cls", STUBS)
def test_stub_raises_helpful_notimplemented(cls):
    b = cls()
    req = AgentRequest(task="x", context=[], skills=[], task_id="t")
    with pytest.raises(NotImplementedError) as exc:
        b.run(req)
    msg = str(exc.value)
    assert any(hint in msg.lower() for hint in
               ("configure", "api key", "daemon", "cli", "url", "replace this stub"))

def test_claude_code_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = ClaudeCodeBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_codex_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = CodexBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "JARVIS_LIVE" in str(exc.value)

def test_grok_is_no_longer_a_stub(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    b = GrokBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(AgentRequest(task="x", context=[], skills=[], task_id="t"))
    assert "XAI_API_KEY" in str(exc.value)
```

- [ ] **Step 4: Run**

- `pytest tests/orchestrator/test_grok_backend.py -v -m "not live"` — expect 6 passed, 1 deselected.
- `pytest tests/orchestrator/test_backends_stub.py -v` — expect 5 + 2 + 3 = 10 passed.
- `pytest -q -m "not live"` — expect **179 passed** (173 prior + 6 new).

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/backends/grok.py tests/orchestrator/test_grok_backend.py tests/orchestrator/test_backends_stub.py
git commit -m "feat(orchestrator/backends): real Grok HTTP backend (gated by XAI_API_KEY)"
```

---

## Self-review

- Coverage: success path ✓, non-200 with error body ✓, network error ✓, empty choices ✓, argv-like body assertions ✓, context+skills in prompt ✓, no-key gate ✓, live smoke behind marker ✓.
- No placeholders.
- Safety: no retry on failure — orchestrator's `@verified` wrapper handles retry semantics. Duplicating retry here would cause 4× API calls for a single failure.
- Client ownership: if the caller injects a client, we DON'T close it. If we built the default, we close it in the `finally`.
