"""LLM-backed planner: turns a free-text goal into a JSON plan of Steps.

The planner uses any Agent (HermesBackend, GrokBackend, etc.) — for v1 we
recommend Grok because it's fast and good at structured output.

Fallback when the LLM can't produce valid JSON: a one-step plan that asks
the primary agent (Hermes) to answer the goal directly. Always terminates.
"""
from __future__ import annotations
import json, re
from typing import Any
from jarvis.executor.models import Plan, Step, Tool
from jarvis.orchestrator.agent import Agent, AgentRequest

PLANNER_PROMPT = """You are the planner for Jarvis, a multi-step agentic AI on a Mac.
Given a USER GOAL, output a JSON object with a list of STEPS that will achieve it.

Each step has exactly these fields:
  - tool:  one of:
      vision.screenshot, vision.detect,
      control.click, control.type, control.press, control.open_app,
      control.focus, control.applescript, control.browser,
      agent.hermes, agent.claude_code, agent.codex, agent.grok, agent.local_hermes,
      memory.recall, memory.remember,
      done
  - args:  dict of tool-specific arguments (strings or numbers)
  - refs:  dict mapping an arg name to a prior step id whose output should be used
           Example: {"target": "<step_id_of_vision.detect>"} means "use that step's
           output as the `target` for this tool".
  - rationale: one-line reason

Rules:

ACTION VERBS (click, type, open, press, send, navigate, scroll, focus,
write, paste, drag, enter, submit) MUST use `control.*` tools that actually
move the cursor / keyboard:
  • "open X"                → control.open_app with args.name = "X"
  • "type / write / enter"  → control.type with args.text = "..."
  • "press / hit / enter key" → control.press with args.keys = ["cmd","a"]
  • "click / tap / press button"  → vision.screenshot, vision.detect, then
                                     control.click with args.label = "<text>"
  • "scroll up/down"       → control.scroll with args.dy = +N or -N
  • "focus / switch to X"  → control.focus with args.app = "X"
  • "navigate / open URL"  → control.browser with args.kind="navigate" arg=<url>
  • For anything in iMessage / Messages / Notes / Finder that has an
    AppleScript shape: control.applescript with args.script = "..."

KNOWLEDGE / REASONING (summarize, explain, describe, what-is, count from
detections, analyze) uses agent.* tools. Use agent.hermes for chat,
agent.grok for fresh web data, agent.claude_code for repo/code work.

SEEING: before clicking at an unknown position you MUST
  1) control.open_app or control.focus to front the target app,
  2) vision.screenshot,
  3) vision.detect,
  4) control.click with args.label that matches the element you want.

AGENT SELECTION FOR DELEGATED WORK — pick the CHEAPEST agent that can do
the job. Never delegate coding to Hermes if Claude Code or Codex can do it:

  • CODE / FILE / REPO / SOFTWARE goals → agent.claude_code
    "write a python script", "build a react app", "refactor auth.py",
    "create a snake game as HTML", "fix a bug in X", "add tests",
    "generate a config", "set up a package" — use Claude Code.
    Pass the full spec and acceptance criteria in args.prompt.
    Claude Code writes files directly + is token-efficient (1-3 turns vs
    Hermes's 60-turn loop).

  • BACKGROUND / LONG-RUNNING / BROWSER-AGENT / DEV-CONTAINER goals
    → agent.codex
    "run a long task", "iterate on a large repo", "browse the web and
    scrape X", "set up a cloud dev environment" — Codex has sandboxed
    execution + browser + async.

  • WEB / LIVE / RECENT-INFO / SOCIAL goals → agent.grok
    "latest news", "current price of X", "what did @user just post",
    "weather today".

  • macOS / iMessage / AppleNotes / GUI / CONVERSATION / LEARNING LOOP
    → agent.hermes
    "open iMessage and send ...", "save to Apple Notes", "find my iPhone",
    "remember my preferences", general chat, multi-turn conversation.
    Hermes's strengths: 77 macOS-oriented skills + persistent session
    memory + learning-loop. Use ONLY when the goal is about interacting
    with your mac or having a conversation — NOT for writing code.

  • OFFLINE / PRIVATE / SENSITIVE → agent.local_hermes.

For BUILDS: write one args.prompt that lists:
  - the deliverables and where to save them (e.g. /tmp/jarvis-build/<slug>/)
  - acceptance checks (file exists, non-empty, valid syntax)
  - instruct the agent to verify after writing.
  - IMPORTANT: say "write RAW file contents with literal `<` `>` `&` `"`
    characters. DO NOT HTML-escape or entity-encode the file contents.
    The file on disk must be directly openable by a browser / interpreter."
One rich step is enough — Claude Code / Codex also have internal
multi-turn ability.

STRUCTURE:
- First step: if you need to see, start with control.focus / open_app.
- End with `done` whose args.answer_from_step: "<previous>" OR an explicit
  args.answer string that includes the real result from prior steps.
- Max 10 steps. Be concrete. Every step is an action, not a thought.
- Output ONLY valid JSON. No prose, no markdown, no ``` fences.

SHAPE:
{
  "steps": [
    {"tool": "...", "args": {...}, "refs": {...}, "rationale": "..."},
    ...
  ]
}
"""


_ALLOWED_TOOLS = {
    "vision.screenshot", "vision.detect",
    "control.click", "control.type", "control.press", "control.open_app",
    "control.focus", "control.applescript", "control.browser",
    "agent.hermes", "agent.claude_code", "agent.codex",
    "agent.grok", "agent.local_hermes",
    "memory.recall", "memory.remember",
    "done",
}


def _extract_json(text: str) -> str | None:
    """Grok sometimes wraps JSON in ```json fences or extra prose. Pull the first
    top-level JSON object out."""
    # strip ```json fences
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _validate_plan(raw: dict) -> Plan | None:
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list):
        return None
    steps: list[Step] = []
    for s in steps_raw:
        if not isinstance(s, dict):
            return None
        tool = s.get("tool")
        if tool not in _ALLOWED_TOOLS:
            return None
        args = s.get("args") or {}
        refs = s.get("refs") or {}
        if not isinstance(args, dict) or not isinstance(refs, dict):
            return None
        steps.append(Step(
            tool=tool, args=args, refs=refs,
            rationale=str(s.get("rationale", "")),
        ))
    if not steps:
        return None
    return Plan(goal="", steps=steps)


class Planner:
    def __init__(self, planner_agent: Agent):
        self.agent = planner_agent

    def decompose(self, goal: str) -> Plan:
        prompt = (
            PLANNER_PROMPT
            + "\nUSER GOAL: " + goal
            + "\n\nJSON:"
        )
        req = AgentRequest(task=prompt, context=[], skills=[], task_id="planner")
        res = self.agent.run(req)
        if not res.ok or not res.output:
            return self._fallback(goal, reason=res.reason or "planner LLM failed")
        raw_json = _extract_json(res.output)
        if not raw_json:
            return self._fallback(goal, reason="no JSON in planner output")
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as e:
            return self._fallback(goal, reason=f"json decode: {e}")
        plan = _validate_plan(parsed)
        if plan is None:
            return self._fallback(goal, reason="plan validation failed")
        plan.goal = goal
        # Ensure the plan terminates with `done`
        if plan.steps[-1].tool != "done":
            plan.steps.append(Step(
                tool="done", args={"answer": "(no explicit answer produced)"},
                rationale="auto-terminator",
            ))
        return plan

    def replan(
        self, goal: str, history: list, blocker: str,
    ) -> Plan:
        history_str = "\n".join(
            f"- step {h.tool}: ok={h.ok} out={str(h.output)[:120]} reason={h.reason}"
            for h in history[-5:]
        )
        prompt = (
            PLANNER_PROMPT
            + "\nUSER GOAL: " + goal
            + "\n\nEARLIER STEPS:\n" + (history_str or "(none)")
            + "\n\nBLOCKER: " + blocker
            + "\n\nReplan the remaining work to recover. Output fresh JSON.\n\nJSON:"
        )
        req = AgentRequest(task=prompt, context=[], skills=[], task_id="replanner")
        res = self.agent.run(req)
        if not res.ok:
            return self._fallback(goal, reason="replanner failed")
        raw_json = _extract_json(res.output or "")
        if not raw_json:
            return self._fallback(goal, reason="no JSON in replanner output")
        try:
            parsed = json.loads(raw_json)
        except Exception:
            return self._fallback(goal, reason="replanner json decode")
        plan = _validate_plan(parsed) or self._fallback(goal, reason="replanner invalid")
        plan.goal = goal
        return plan

    @staticmethod
    def _fallback(goal: str, *, reason: str) -> Plan:
        """Single-step plan: ask Hermes directly. Guarantees termination."""
        return Plan(
            goal=goal,
            notes=f"fallback plan: {reason}",
            steps=[
                Step(tool="agent.hermes", args={"prompt": goal},
                     rationale="fallback single-step"),
                Step(tool="done", args={"answer_from_step": "<previous>"},
                     refs={"answer_from_step": "<previous>"},
                     rationale="terminate"),
            ],
        )
