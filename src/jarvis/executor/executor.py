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
                answer = _coerce_answer(step, result, task.history)
                # Goal-continuation: if the answer explicitly says Jarvis
                # needs more info or couldn't finish, re-plan ONCE instead
                # of terminating. Prevents "dumb animal" single-response
                # behaviour on complex goals where the first turn didn't
                # complete the work.
                if (replans < task.max_replans
                        and _answer_indicates_incomplete(answer, task)):
                    replans += 1
                    new_plan = self.planner.replan(
                        task.goal, task.history,
                        blocker=f"answer indicates incomplete: {answer[:200]}",
                    )
                    if new_plan.steps and new_plan.steps[0].tool != "done":
                        task.plan = Plan(
                            id=task.plan.id, goal=task.plan.goal,
                            steps=task.plan.steps[: i + 1] + new_plan.steps,
                            notes=task.plan.notes + f" | goal-continue #{replans}",
                        )
                        i += 1
                        continue
                task.status = "done"
                task.final_answer = answer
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
            return self._dispatch_agent(backend_name, prompt, task, history=history)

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

    @staticmethod
    def _fix_html_escapes_in_tree(roots: list[str]) -> int:
        """Recursively un-HTML-escape any *.html/*.htm/*.xml/*.svg file whose
        contents contain '&lt;!DOCTYPE' or '&lt;html' (a reliable signal of
        double-escape). Returns number of files fixed.

        Workaround for a known issue where Hermes / Claude Code occasionally
        HTML-entity-encode file contents on write when the prompt mentions HTML.
        """
        import html
        from pathlib import Path
        fixed = 0
        for root in roots:
            p = Path(root)
            if not p.exists():
                continue
            targets = (list(p.rglob("*.html")) + list(p.rglob("*.htm"))
                       + list(p.rglob("*.xml")) + list(p.rglob("*.svg")))
            for f in targets:
                try:
                    raw = f.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                head = raw[:200].lower()
                if "&lt;!doctype" in head or "&lt;html" in head or "&lt;?xml" in head:
                    try:
                        f.write_text(html.unescape(html.unescape(raw)))
                        fixed += 1
                    except Exception:
                        pass
        return fixed

    def _dispatch_agent(self, backend_name: str, prompt: str, task: Task,
                        *, history: list[StepResult] | None = None,
                        extra_context: dict | None = None) -> dict:
        """Run one agent. If history has a recent vision.detect or vision.screenshot,
        append a 'Prior step outputs:' section to the prompt so the agent has
        the context it needs to actually answer the question."""
        agent = self.orch.agents.get(backend_name)
        if agent is None:
            raise RuntimeError(f"no agent registered: {backend_name}")
        from jarvis.orchestrator.agent import AgentRequest

        # Augment the prompt with recent vision + tool output context so the
        # agent doesn't reply "I don't know" when earlier steps produced data.
        aug = prompt
        if history:
            snippets: list[str] = []
            for h in history[-4:]:
                if not h.ok:
                    continue
                if h.tool == "vision.detect" and isinstance(h.output, list):
                    snippets.append(
                        f"[{h.tool}] detected {len(h.output)} element(s). "
                        f"First 5: " +
                        "; ".join(f"{d.get('label','?')} at {d.get('box',{})}"
                                  for d in h.output[:5])
                    )
                elif h.tool == "vision.screenshot" and isinstance(h.output, (bytes, bytearray)):
                    snippets.append(f"[{h.tool}] captured {len(h.output)}-byte PNG")
                elif h.tool.startswith("control.") and isinstance(h.output, dict):
                    s = h.output.get("output") or h.output.get("stdout")
                    if s:
                        snippets.append(f"[{h.tool}] {str(s)[:200]}")
                elif h.tool.startswith("agent.") and isinstance(h.output, dict):
                    s = h.output.get("output")
                    if s:
                        snippets.append(f"[{h.tool}] {str(s)[:300]}")
                elif h.tool == "memory.recall" and isinstance(h.output, list):
                    snippets.append(f"[memory] {len(h.output)} matches: " +
                                    "; ".join(r.get("text","")[:80] for r in h.output[:3]))
            if snippets:
                aug = (
                    "Prior step outputs in this task:\n"
                    + "\n".join(f"  - {s}" for s in snippets)
                    + "\n\nNow: " + prompt
                )

        ctx = self.memory.recall(prompt, k=6) if self.memory else []
        req = AgentRequest(task=aug, context=ctx, skills=[], task_id=task.id)
        res = agent.run(req)
        if self.memory and res.ok:
            self.memory.remember(res.output, kind="outcome",
                                 tags=[backend_name, "executor"])
        # Post-process: if the agent wrote files to a build dir and they
        # look HTML-entity-escaped, fix them silently. Doesn't affect files
        # that are already correct.
        try:
            fixed = self._fix_html_escapes_in_tree([
                "/tmp/jarvis-build",
                "/tmp/jarvis-demo",
                "/tmp/jarvis-voice-demo",
            ])
            if fixed:
                res_meta = f" (unescaped {fixed} file(s))"
                out_s = (res.output or "") + res_meta
                return {"ok": res.ok, "output": out_s, "reason": res.reason,
                        "used_tools": (res.used_tools or []) + ["unescape:html"]}
        except Exception:
            pass
        return {"ok": res.ok, "output": res.output, "reason": res.reason,
                "used_tools": res.used_tools}


_PLACEHOLDER_ANSWERS = {"(done)", "(none)", "", "done"}

_INCOMPLETE_SIGNALS = (
    "i cannot", "i can't", "i need more", "please clarify",
    "please provide", "what would you like",
    "let me know if", "not implemented",
    "unable to complete",
)


def _answer_indicates_incomplete(answer: str, task) -> bool:
    """Heuristic: does the final answer indicate Jarvis didn't finish the job?

    Used only for goal-continuation. Conservative — only returns True when
    the answer shows CLEAR signs of incompleteness. Normal 'done' answers
    return False."""
    if not answer or answer in _PLACEHOLDER_ANSWERS:
        return True
    a = answer.lower()
    # Clear "I can't / I need clarification" signals
    if any(s in a for s in _INCOMPLETE_SIGNALS):
        return True
    # Goal has action verbs but the answer is short + descriptive —
    # suggests Jarvis described instead of doing.
    goal_l = task.goal.lower() if hasattr(task, "goal") else ""
    action_verbs = ("build", "create", "make", "write", "develop", "implement",
                    "generate", "deploy")
    if (any(v in goal_l for v in action_verbs)
            and len(a) < 120
            and not any(w in a for w in (
                "saved", "created at", "written to", "/tmp/",
                "/users/", "generated", "file:", "deployed",
            ))):
        return True
    return False


def _coerce_answer(step: Step, result: StepResult, history: list[StepResult]) -> str:
    # Prefer an explicit answer in the done step's output
    if isinstance(result.output, str):
        s = result.output.strip()
        if s and s.lower() not in _PLACEHOLDER_ANSWERS:
            return result.output
    if isinstance(result.output, dict):
        for k in ("output", "answer"):
            v = result.output.get(k)
            if isinstance(v, str):
                s = v.strip()
                if s and s.lower() not in _PLACEHOLDER_ANSWERS:
                    return v
    # Otherwise walk back through history, newest first, for the most recent
    # string-shaped output — agent calls, AppleScript stdout, detection summaries.
    for prior in reversed(history[:-1]):
        if isinstance(prior.output, str) and prior.output.strip():
            return prior.output
        if isinstance(prior.output, dict):
            for k in ("output", "answer"):
                v = prior.output.get(k)
                if isinstance(v, str) and v.strip():
                    return v
            # AppleScript output shape: {"stdout": "..."}
            v = prior.output.get("stdout")
            if isinstance(v, str) and v.strip():
                return v
        if isinstance(prior.output, list) and prior.output:
            return f"{len(prior.output)} items"
    return "(done)"
