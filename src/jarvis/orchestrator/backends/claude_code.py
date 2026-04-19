# src/jarvis/orchestrator/backends/claude_code.py
from __future__ import annotations
from jarvis.orchestrator.agent import AgentRequest, AgentResult

class ClaudeCodeBackend:
    name = "claude_code"
    capabilities = frozenset({"repo", "refactor", "tests", "implementation"})

    def run(self, req: AgentRequest) -> AgentResult:
        raise NotImplementedError(
            "ClaudeCodeBackend not yet wired. Install the Claude Code CLI "
            "and set ANTHROPIC_API_KEY, then replace this stub."
        )
