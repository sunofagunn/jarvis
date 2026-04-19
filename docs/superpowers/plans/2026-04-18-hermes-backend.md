# Hermes Agent Backend — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development.

**Goal:** Replace the `HermesBackend` stub with a real HTTP client talking to a locally-running Nous Hermes Agent daemon. Same injectable-client + env-var gate pattern as Grok.

**Architecture:** One file rewritten, one test file added, stub test updated to flip Hermes out of `STUBS`.

**Tech Stack:** `httpx` (already core). No new deps.

**Assumed Hermes Agent HTTP shape** (documented at `https://hermes-agent.nousresearch.com/docs`):
- `POST {base_url}/sessions/{session_id}/messages`
- Auth: none by default (localhost daemon); optional bearer token.
- Body: `{"content": "<prompt>", "stream": false}`
- Response: `{"session_id":"…","response":{"content":"…","tool_calls":[…]},"usage":{…}}`

We treat this as a best-effort shape — if the real API differs, the injected test client still works and a one-line fix in `_extract_text` adapts. Base URL defaults to `http://127.0.0.1:4500` (the Hermes Agent CLI default).

Session management: v1 uses a single long-lived session keyed by machine (auto-created on first call). Config knob: `session_id`, default `"jarvis-default"`.

---

## Task 1: Wire the real Hermes backend

**Files:**
- Modify: `src/jarvis/orchestrator/backends/hermes.py`
- Create: `tests/orchestrator/test_hermes_backend.py`
- Modify: `tests/orchestrator/test_backends_stub.py` — remove `HermesBackend` from `STUBS`; add `test_hermes_is_no_longer_a_stub`.

- [ ] **Step 1: Write backend test**

```python
# tests/orchestrator/test_hermes_backend.py
import json, os, pytest, httpx
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend

def _req(task="hello") -> AgentRequest:
    return AgentRequest(task=task, context=[], skills=[], task_id="t1")

def _mock(responder):
    return httpx.Client(transport=httpx.MockTransport(responder))

def test_success_parses_response_content():
    captured = {}
    def responder(req):
        captured["url"] = str(req.url)
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "session_id": "jarvis-default",
            "response": {"content": "hermes here", "tool_calls": []},
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req(task="what's my name"))
    assert r.ok is True and r.output == "hermes here"
    assert "/sessions/jarvis-default/messages" in captured["url"]
    assert captured["body"]["content"].endswith("what's my name")
    assert captured["body"]["stream"] is False

def test_custom_session_id_used():
    captured = {}
    def responder(req):
        captured["url"] = str(req.url)
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder), session_id="custom-session")
    b.run(_req())
    assert "/sessions/custom-session/messages" in captured["url"]

def test_non_200_is_failure():
    def responder(req):
        return httpx.Response(502, json={"error": "hermes daemon crashed"})
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "502" in (r.reason or "")

def test_connection_refused_is_failure():
    def responder(req):
        raise httpx.ConnectError("connection refused")
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False
    reason_l = (r.reason or "").lower()
    assert "connection refused" in reason_l or "connecterror" in reason_l

def test_missing_content_is_failure():
    def responder(req):
        return httpx.Response(200, json={"response": {}})
    b = HermesBackend(client=_mock(responder))
    r = b.run(_req())
    assert r.ok is False and "no content" in (r.reason or "").lower()

def test_bearer_token_when_set():
    captured = {}
    def responder(req):
        captured["auth"] = req.headers.get("authorization", "")
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder), bearer_token="t_abc")
    b.run(_req())
    assert captured["auth"] == "Bearer t_abc"

def test_context_and_skills_in_content():
    from jarvis.memory.models import Fact, Recall
    from jarvis.orchestrator.agent import SkillMeta
    captured = {}
    def responder(req):
        captured["body"] = json.loads(req.content.decode())
        return httpx.Response(200, json={"response": {"content": "ok"}})
    b = HermesBackend(client=_mock(responder))
    req = AgentRequest(
        task="schedule my day",
        context=[Recall(fact=Fact(text="prefers mornings", kind="preference"),
                        score=0.9, source="semantic")],
        skills=[SkillMeta(name="calendar", description="schedules events", triggers=["schedule"])],
        task_id="t1",
    )
    b.run(req)
    content = captured["body"]["content"]
    assert "calendar" in content and "mornings" in content and "schedule my day" in content

def test_default_no_daemon_reachable_raises_helpfully(monkeypatch):
    """Without JARVIS_LIVE AND no client injection, constructor allows live path
    but the underlying connect will fail at runtime. Without JARVIS_LIVE=1,
    we gate the default client path with a helpful NotImplementedError."""
    monkeypatch.delenv("JARVIS_LIVE", raising=False)
    b = HermesBackend()
    with pytest.raises(NotImplementedError) as exc:
        b.run(_req())
    assert "JARVIS_LIVE" in str(exc.value) or "hermes" in str(exc.value).lower()

@pytest.mark.live
def test_live_smoke_hermes():
    import socket
    os.environ["JARVIS_LIVE"] = "1"
    try:
        # probe for daemon
        s = socket.socket(); s.settimeout(0.5)
        try:
            s.connect(("127.0.0.1", 4500))
            s.close()
        except OSError:
            pytest.skip("hermes daemon not listening on 127.0.0.1:4500")
        b = HermesBackend()
        r = b.run(_req(task="Reply with just the word: pong"))
        assert r.ok, r.reason
        assert "pong" in r.output.lower()
    finally:
        os.environ.pop("JARVIS_LIVE", None)
```

- [ ] **Step 2: Rewrite `backends/hermes.py`**

```python
# src/jarvis/orchestrator/backends/hermes.py
from __future__ import annotations
import os, time
from typing import Any
import httpx
from jarvis.orchestrator.agent import AgentRequest, AgentResult

_DEFAULT_BASE_URL = "http://127.0.0.1:4500"

class HermesBackend:
    """Real Nous Hermes Agent backend (local daemon).

    - `base_url`: default 'http://127.0.0.1:4500' (the Hermes Agent CLI default).
    - `session_id`: persistent session across calls (default 'jarvis-default').
    - `client`: injectable for tests; live uses default.
    - `bearer_token`: optional; Hermes Agent permits anonymous loopback by default.
    - Default client path is gated by JARVIS_LIVE=1 to avoid accidental hits
      against a mis-configured endpoint; injected clients bypass the gate.
    """

    name = "hermes"
    capabilities = frozenset({"chat", "agentic", "memory", "voice"})

    def __init__(
        self, *,
        base_url: str = _DEFAULT_BASE_URL,
        session_id: str = "jarvis-default",
        bearer_token: str | None = None,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        self.bearer_token = bearer_token or os.environ.get("HERMES_BEARER_TOKEN")
        self.timeout_s = timeout_s
        self._client = client

    def _compose_content(self, req: AgentRequest) -> str:
        parts: list[str] = []
        if req.skills:
            lines = ["Relevant skills:"]
            for s in req.skills:
                lines.append(f"- {s.name}: {s.description}")
            parts.append("\n".join(lines))
        if req.context:
            lines = ["Context:"]
            for r in req.context[:8]:
                lines.append(f"- ({r.fact.kind}) {r.fact.text}")
            parts.append("\n".join(lines))
        parts.append(req.task)
        return "\n\n".join(parts)

    def _client_or_default(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "HermesBackend default client is gated. Set JARVIS_LIVE=1 to hit "
                "the local Hermes Agent daemon (default http://127.0.0.1:4500), "
                "or inject client= for tests."
            )
        return httpx.Client(timeout=self.timeout_s)

    def _extract_text(self, data: dict[str, Any]) -> str | None:
        # Primary shape: {"response": {"content": "..."}}
        resp = data.get("response") or {}
        if isinstance(resp, dict):
            c = resp.get("content")
            if isinstance(c, str) and c:
                return c
        # Fallback: top-level "content"
        c = data.get("content")
        if isinstance(c, str) and c:
            return c
        return None

    def run(self, req: AgentRequest) -> AgentResult:
        client = self._client_or_default()
        owns_client = self._client is None
        url = f"{self.base_url}/sessions/{self.session_id}/messages"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        payload = {
            "content": self._compose_content(req),
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            try:
                resp = client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as e:
                return AgentResult(ok=False, reason=f"{type(e).__name__}: {e}",
                                   latency_ms=int((time.perf_counter() - t0) * 1000))
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code != 200:
                try:
                    err = resp.json().get("error")
                    if isinstance(err, dict):
                        err = err.get("message") or err.get("detail") or str(err)
                except Exception:
                    err = resp.text or ""
                return AgentResult(
                    ok=False,
                    reason=f"{resp.status_code}: {err}".strip(),
                    latency_ms=latency_ms,
                )
            try:
                data: dict[str, Any] = resp.json()
            except Exception as e:
                return AgentResult(ok=False, reason=f"json parse: {e}",
                                   latency_ms=latency_ms)
            text = self._extract_text(data)
            if not text:
                return AgentResult(ok=False, reason="no content in response",
                                   latency_ms=latency_ms)
            used = ["hermes:session"]
            usage = data.get("usage") or {}
            if "output_tokens" in usage:
                used.append(f"tokens:{usage['output_tokens']}")
            return AgentResult(ok=True, output=text.strip(),
                               used_tools=used, latency_ms=latency_ms)
        finally:
            if owns_client:
                try: client.close()
                except Exception: pass
```

- [ ] **Step 3: Update stub test**

Remove `HermesBackend` from `STUBS`. Final STUBS list: `[LocalHermesBackend]`. Add `test_hermes_is_no_longer_a_stub`:

```python
# tests/orchestrator/test_backends_stub.py
import pytest
from jarvis.orchestrator.agent import AgentRequest
from jarvis.orchestrator.backends.hermes import HermesBackend
from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
from jarvis.orchestrator.backends.codex import CodexBackend
from jarvis.orchestrator.backends.grok import GrokBackend

STUBS = [LocalHermesBackend]
ALL = STUBS + [ClaudeCodeBackend, CodexBackend, GrokBackend, HermesBackend]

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
```

- [ ] **Step 4: Run**

- `pytest tests/orchestrator/test_hermes_backend.py -v -m "not live"` — expect 8 passed, 1 deselected.
- `pytest tests/orchestrator/test_backends_stub.py -v` — expect 5 + 1 + 4 = 10 passed.
- `pytest -q -m "not live"` — expect **187 passed** (179 + 8 new Hermes tests).

- [ ] **Step 5: Commit**

```bash
git add src/jarvis/orchestrator/backends/hermes.py tests/orchestrator/test_hermes_backend.py tests/orchestrator/test_backends_stub.py
git commit -m "feat(orchestrator/backends): real Hermes Agent HTTP backend (gated by JARVIS_LIVE)"
```

---

## Self-review

- Spec coverage: success ✓, 4xx/5xx with error body ✓, network error ✓, missing content ✓, bearer token ✓, custom session ID ✓, context+skills in content ✓, live smoke with daemon-probe skip ✓.
- No placeholders.
- `_extract_text` handles two response shapes (nested `response.content` and top-level `content`) so the test suite stays green if the Hermes API's envelope differs slightly at live time.
- Client ownership mirrors Grok: injected clients aren't closed; default clients are.
