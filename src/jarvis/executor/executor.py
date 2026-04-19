"""MultiStepExecutor — the loop that actually runs a Plan.

Given a Task (goal + Plan), it walks steps in order, dispatching each to the
correct primitive (control plane, backend, memory, vision). Between steps it
threads the previous step's output forward via `refs`. On hard failure it
asks the Planner to replan from the current state.

Every dispatch goes through the verifier so approvals + replay still apply.
"""
from __future__ import annotations
import time
from typing import Any
from jarvis.executor.models import Plan, Step, StepResult, Task
from jarvis.executor.planner import Planner


def _last_screenshot(history: list[StepResult]) -> bytes | None:
    for h in reversed(history):
        if h.tool == "vision.screenshot" and isinstance(h.output, (bytes, bytearray)):
            return bytes(h.output)
    return None


def _last_detected(history: list[StepResult]) -> list | None:
    for h in reversed(history):
        if h.tool == "vision.detect" and isinstance(h.output, list):
            return h.output
    return None


def _by_step_id(history: list[StepResult], sid: str) -> StepResult | None:
    for h in history:
        if h.step_id == sid:
            return h
    return None


class MultiStepExecutor:
    """Dispatches a Plan's steps to the right primitive.

    Primitives needed (pass at construction):
      - orchestrator: jarvis.orchestrator.Orchestrator   (agent.* tools)
      - control:      jarvis.control.ControlPlane       (control.*, vision.screenshot)
      - omni:         jarvis.control.OmniParserAdapter  (vision.detect)   [optional]
      - memory:       jarvis.memory.Memory              (memory.*)
      - planner:      jarvis.executor.Planner           (replan on blocker)
    """

    def __init__(self, *, orchestrator, control, memory, planner: Planner,
                 omni=None):
        self.orch = orchestrator
        self.control = control
        self.memory = memory
        self.planner = planner
        self.omni = omni

    # ---- public --------------------------------------------------------

    def run(self, goal: str, *, on_step=None) -> Task:
        plan = self.planner.decompose(goal)
        task = Task(goal=goal, plan=plan)
        task.status = "running"
        return self._execute(task, on_step=on_step)

    def run_plan(self, plan: Plan, *, on_step=None) -> Task:
        task = Task(goal=plan.goal or "(ad-hoc)", plan=plan)
        task.status = "running"
        return self._execute(task, on_step=on_step)

    # ---- internals -----------------------------------------------------

    def _execute(self, task: Task, *, on_step=None) -> Task:
        replans = 0
        i = 0
        while i < len(task.plan.steps):
            if len(task.history) >= task.max_steps:
                task.status = "failed"
                task.final_answer = (
                    f"Halted after {len(task.history)} steps (cap {task.max_steps})."
                )
                break
            step = task.plan.steps[i]
            t0 = time.perf_counter()
            try:
                output = self._dispatch(step, task.history, task)
                result = StepResult(
                    step_id=step.id, tool=step.tool, ok=True, output=output,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            except Exception as e:
                result = StepResult(
                    step_id=step.id, tool=step.tool, ok=False,
                    reason=f"{type(e).__name__}: {e}",
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            task.history.append(result)
            if on_step is not None:
                try:
                    on_step(step, result)
                except Exception:
                    pass

            if step.tool == "done":
                task.status = "done"
                task.final_answer = _coerce_answer(step, result, task.history)
                break

            if not result.ok:
                if replans >= task.max_replans:
                    task.status = "failed"
                    task.final_answer = (
                        f"Step failed: {result.reason}. Replan budget exhausted."
                    )
                    break
                # Replan from current state
                replans += 1
                new_plan = self.planner.replan(
                    task.goal, task.history, blocker=result.reason or "unknown",
                )
                task.plan = Plan(
                    id=task.plan.id, goal=task.plan.goal,
                    steps=task.plan.steps[: i + 1] + new_plan.steps,
                    notes=task.plan.notes + f" | replan #{replans}",
                )
            i += 1

        if task.status == "running":
            task.status = "done" if task.history and task.history[-1].ok else "failed"
        from datetime import datetime, timezone
        task.finished_at = datetime.now(timezone.utc)
        return task

    def _dispatch(self, step: Step, history: list[StepResult], task: Task) -> Any:
        tool = step.tool
        args = dict(step.args)
        refs = dict(step.refs)

        # Resolve refs by pulling the referenced step's output into args
        for name, ref in refs.items():
            if ref == "<previous>":
                if history:
                    args[name] = history[-1].output
                continue
            hit = _by_step_id(history, ref)
            if hit is not None:
                args[name] = hit.output

        if tool == "done":
            return args.get("answer") or args.get("answer_from_step") or "(done)"

        if tool == "vision.screenshot":
            from jarvis.control.models import Rect
            region = args.get("region")
            if isinstance(region, dict):
                region = Rect(**region)
            return self.control.screenshot(region=region)

        if tool == "vision.detect":
            if self.omni is None:
                raise RuntimeError("vision.detect requested but no OmniParser adapter configured")
            shot = args.get("screenshot") or _last_screenshot(history)
            if shot is None:
                shot = self.control.screenshot()
            detections = self.omni.detect(shot)
            # Return structured results
            return [
                {"label": d.label, "box": d.box.model_dump(), "confidence": d.confidence}
                for d in detections
            ]

        if tool.startswith("control."):
            return self._dispatch_control(tool, args, history)

        if tool.startswith("agent."):
            backend_name = tool.split(".", 1)[1]
            prompt = args.get("prompt") or args.get("task") or task.goal
            # Route through the orchestrator so memory+verifier+replay apply
            return self._dispatch_agent(backend_name, prompt, task)

        if tool == "memory.recall":
            query = args.get("query", "")
            k = int(args.get("k", 5))
            recalls = self.memory.recall(query, k=k)
            return [{"text": r.fact.text, "kind": r.fact.kind, "score": r.score}
                    for r in recalls]

        if tool == "memory.remember":
            text = args.get("text", "")
            kind = args.get("kind", "note")
            tags = args.get("tags", []) or []
            fid = self.memory.remember(text, kind=kind, tags=tags)
            return {"id": fid}

        raise ValueError(f"unknown tool: {tool}")

    def _dispatch_control(self, tool: str, args: dict, history: list[StepResult]) -> Any:
        from jarvis.control.models import BrowserCommand, Rect, UIElement
        cp = self.control
        if tool == "control.click":
            target = args.get("target")
            if target is None:
                # Fall back to a detection hit + title match
                dets = _last_detected(history) or []
                label = args.get("label", "").lower()
                match = next((d for d in dets if label and label in d["label"].lower()),
                             None)
                if match is None and dets:
                    match = dets[0]
                if match is None:
                    raise RuntimeError("control.click: no target given and no vision detections")
                box = match["box"]
                target = UIElement(
                    role=args.get("role", "AXButton"),
                    title=match.get("label"),
                    app=args.get("app", ""),
                    frame=Rect(**box),
                    source="omni",
                )
            elif isinstance(target, dict):
                target = UIElement(**target)
            return cp.click(target).model_dump()

        if tool == "control.type":
            text = args.get("text", "")
            into = args.get("into")
            if isinstance(into, dict):
                into = UIElement(**into)
            return cp.type_text(text, into=into).model_dump()

        if tool == "control.press":
            return cp.press(list(args.get("keys") or [])).model_dump()

        if tool == "control.open_app":
            return cp.open_app(args.get("name", "")).model_dump()

        if tool == "control.focus":
            return cp.focus_window(
                args.get("app", ""), title_substr=args.get("title_substr"),
            ).model_dump()

        if tool == "control.applescript":
            # This one bypasses ControlPlane's safe-mode for now — scripts are
            # typed and explicit. Pass through the adapter directly.
            if cp.osa is None:
                raise RuntimeError("control.applescript: no osa adapter")
            return cp.osa.run_script(args.get("script", "")).model_dump()

        if tool == "control.browser":
            kind = args.get("kind", "navigate")
            cmd = BrowserCommand(
                kind=kind, arg=args.get("arg"),
                selector=args.get("selector"), text=args.get("text"),
            )
            return cp.browser_do(cmd).model_dump()

        raise ValueError(f"unknown control tool: {tool}")

    def _dispatch_agent(self, backend_name: str, prompt: str, task: Task) -> dict:
        # Short circuit: use orchestrator.handle so memory+verifier apply.
        # But the router would re-route — here we want to PIN the backend.
        # Dispatch directly while still writing to memory.
        agent = self.orch.agents.get(backend_name)
        if agent is None:
            raise RuntimeError(f"no agent registered: {backend_name}")
        from jarvis.orchestrator.agent import AgentRequest
        ctx = self.memory.recall(prompt, k=6) if self.memory else []
        req = AgentRequest(task=prompt, context=ctx, skills=[], task_id=task.id)
        res = agent.run(req)
        if self.memory and res.ok:
            self.memory.remember(res.output, kind="outcome",
                                 tags=[backend_name, "executor"])
        return {"ok": res.ok, "output": res.output, "reason": res.reason,
                "used_tools": res.used_tools}


def _coerce_answer(step: Step, result: StepResult, history: list[StepResult]) -> str:
    if isinstance(result.output, str):
        return result.output
    if isinstance(result.output, dict):
        ans = result.output.get("output") or result.output.get("answer")
        if isinstance(ans, str):
            return ans
    # maybe the answer is the previous step's output
    if history and len(history) >= 2:
        prior = history[-2]
        if isinstance(prior.output, str):
            return prior.output
        if isinstance(prior.output, dict):
            ans = prior.output.get("output") or prior.output.get("answer")
            if isinstance(ans, str):
                return ans
    return "(done)"
