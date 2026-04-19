# src/jarvis/orchestrator/core.py
from __future__ import annotations
import secrets, string
from jarvis.memory.facade import Memory
from jarvis.orchestrator.agent import Agent, AgentRequest, AgentResult
from jarvis.orchestrator.router import Router
from jarvis.orchestrator.skills import SkillRegistry
from jarvis.verifier import VerifierRuntime, verified

def _task_id() -> str:
    alphabet = string.ascii_lowercase + string.digits
    return "t_" + "".join(secrets.choice(alphabet) for _ in range(8))

class Orchestrator:
    def __init__(
        self,
        *,
        memory: Memory,
        verifier: VerifierRuntime,
        router: Router,
        agents: dict[str, Agent],
        skills: SkillRegistry,
    ):
        self.memory = memory
        self.verifier = verifier
        self.router = router
        self.agents = agents
        self.skills = skills

    def handle(self, user_input: str, *, task_id: str | None = None) -> AgentResult:
        tid = task_id or _task_id()
        task_handle = self.memory.task(tid)

        context = self.memory.recall(user_input, k=12)
        backend_name, confidence = self.router.pick(user_input)
        matched_skills = self.skills.match(user_input, k=5)

        agent = self.agents.get(backend_name)
        if agent is None:
            return AgentResult(ok=False, reason="no_backend")

        req = AgentRequest(
            task=user_input, context=context,
            skills=matched_skills, task_id=tid,
        )

        @verified(
            name=f"orchestrator.{backend_name}",
            runtime=self.verifier,
            postcheck=lambda i, o: bool(o.get("ok")),
        )
        def _call() -> dict:
            res = agent.run(req)
            return res.model_dump()

        tool_result = _call(task_id=tid)

        if tool_result.ok and tool_result.output:
            agent_result = AgentResult.model_validate(tool_result.output)
        else:
            agent_result = AgentResult(
                ok=False,
                reason=tool_result.reason or "backend_failed",
            )

        # write outcome back to memory
        if agent_result.ok:
            self.memory.remember(
                agent_result.output or "(no output)",
                kind="outcome",
                tags=[backend_name],
            )
        else:
            self.memory.remember(
                agent_result.reason or "unknown failure",
                kind="outcome",
                tags=[backend_name, "failed"],
            )

        task_handle.steps_done.append(f"{backend_name}:ok={agent_result.ok}")
        self.memory.save_task(task_handle)

        agent_result.used_tools = [f"orchestrator.{backend_name}"]
        return agent_result
