# src/jarvis/orchestrator/backends/grok.py
from __future__ import annotations
from jarvis.orchestrator.agent import AgentRequest, AgentResult

class GrokBackend:
    name = "grok"
    capabilities = frozenset({"web", "social", "live"})

    def run(self, req: AgentRequest) -> AgentResult:
        raise NotImplementedError(
            "GrokBackend not yet wired. Set XAI_API_KEY in "
            "~/.jarvis/config.yaml, then replace this stub."
        )
