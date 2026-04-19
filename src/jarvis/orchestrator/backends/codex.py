# src/jarvis/orchestrator/backends/codex.py
from __future__ import annotations
from jarvis.orchestrator.agent import AgentRequest, AgentResult

class CodexBackend:
    name = "codex"
    capabilities = frozenset({"browser", "desktop", "frontend", "background"})

    def run(self, req: AgentRequest) -> AgentResult:
        raise NotImplementedError(
            "CodexBackend not yet wired. Install the Codex CLI "
            "and set OPENAI_API_KEY, then replace this stub."
        )
