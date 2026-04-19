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
