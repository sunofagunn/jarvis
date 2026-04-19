# src/jarvis/orchestrator/backends/local_hermes.py
from __future__ import annotations
from jarvis.orchestrator.agent import AgentRequest, AgentResult

class LocalHermesBackend:
    name = "local_hermes"
    capabilities = frozenset({"offline", "private", "chat"})

    def run(self, req: AgentRequest) -> AgentResult:
        raise NotImplementedError(
            "LocalHermesBackend not yet wired. Install mlx extras "
            "('pip install -e .[mlx]') and download Hermes-4 MoE weights, "
            "then replace this stub."
        )
