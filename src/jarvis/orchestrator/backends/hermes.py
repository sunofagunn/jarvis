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
