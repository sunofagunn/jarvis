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
