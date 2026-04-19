"""Live multi-step agentic demo.

Goal: 'Describe what's on my screen right now in one paragraph, then tell
me which app is frontmost.'

This exercises, in one run:
  • Grok as the planner (JSON plan output)
  • vision.screenshot — real pyobjc screen capture
  • vision.detect      — real OmniParser V2 (if weights loaded) OR Fake otherwise
  • agent.grok         — real xAI LLM call with the detections as context
  • control.applescript — real osascript for frontmost-app name
  • agent.hermes       — real Hermes CLI delivering the final phrasing
  • memory.remember    — writes the outcome

Everything flows through the verifier, writes replay rows, and ends with a
final answer.

Usage:
  source .venv-live/bin/activate
  JARVIS_LIVE=1 python scripts/demo_multistep.py
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path


def _load_env_file(path: Path) -> None:
    if not path.exists(): return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    _load_env_file(Path.home() / ".jarvis" / ".env")
    os.environ.setdefault("JARVIS_LIVE", "1")

    from jarvis.memory.facade import Memory
    from jarvis.memory.embeddings import FakeEmbedder
    from jarvis.verifier import (
        EscalationBus, ReplayLog, VerifierRuntime, Presence,
    )
    from jarvis.orchestrator import Orchestrator, Router, SkillRegistry
    from jarvis.orchestrator.backends.claude_code import ClaudeCodeBackend
    from jarvis.orchestrator.backends.codex import CodexBackend
    from jarvis.orchestrator.backends.grok import GrokBackend
    from jarvis.orchestrator.backends.hermes import HermesBackend
    from jarvis.orchestrator.backends.local_hermes import LocalHermesBackend
    from jarvis.control import ControlPlane
    from jarvis.control.adapters.applescript import RealAppleScript
    from jarvis.control.adapters.ax import RealAX
    from jarvis.control.adapters.ax_live import PyObjCAXEngine
    from jarvis.control.adapters.fake import (
        FakeBrowser, FakeOmniParser,
    )
    from jarvis.executor import MultiStepExecutor, Planner

    ROOT = Path("/tmp/jarvis-multistep")
    ROOT.mkdir(exist_ok=True)

    memory = Memory(
        state_db=ROOT / "s.db", lance_path=ROOT / "l",
        vault_path=ROOT / "v", embedder=FakeEmbedder(dim=16),
        autostart_watcher=False,
    )
    bus = EscalationBus()
    verifier = VerifierRuntime(
        replay=ReplayLog(ROOT / "r"), bus=bus,
        presence=Presence(is_afk_override=False),
        mode_provider=lambda: "autonomous",
        approval_timeout=30.0, ask_human_timeout=20.0,
    )
    # Real backends
    hermes = HermesBackend(provider="xai", model="grok-4-latest")
    claude = ClaudeCodeBackend(max_turns=1)
    codex  = CodexBackend(sandbox="read-only")
    grok   = GrokBackend()
    localh = LocalHermesBackend()
    agents = {"hermes": hermes, "claude_code": claude, "codex": codex,
              "grok": grok, "local_hermes": localh}
    skills = SkillRegistry(ROOT / "sk"); (ROOT / "sk").mkdir(exist_ok=True); skills.scan()
    orch = Orchestrator(memory=memory, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)

    # Real control plane
    control = ControlPlane(
        verifier=verifier,
        ax=RealAX(engine=PyObjCAXEngine(depth_limit=2)),
        osa=RealAppleScript(),
        omni=FakeOmniParser(detections=[
            # No real OmniParser engine wired up yet — use a placeholder detection
            # so the demo exercises the vision.detect → click path even without
            # the 1GB model forward pass.
            {"label": "screen region", "box": {"x": 0, "y": 0, "w": 1920, "h": 1200},
             "confidence": 0.5},
        ]),
        browser=FakeBrowser(),
        safe_mode=True,  # reads + dry-runs for writes
    )

    # Grok plans — fast and good at structured output
    planner = Planner(planner_agent=grok)

    goal = (
        "Take a screenshot, list currently running GUI apps, and give me a "
        "one-sentence summary of what's on my screen. Finish with `done`."
    )
    print(f"\n  GOAL: {goal}\n")

    def on_step(step, result):
        mark = "✓" if result.ok else "✗"
        dur = f"{result.latency_ms}ms"
        snippet = str(result.output)[:120].replace("\n", " ")
        print(f"    {mark} {step.tool:22} {dur:>8}  → {snippet}")

    executor = MultiStepExecutor(
        orchestrator=orch, control=control, memory=memory,
        planner=planner, omni=control.omni,
    )
    t0 = time.perf_counter()
    task = executor.run(goal, on_step=on_step)
    elapsed = time.perf_counter() - t0

    print(f"\n  STATUS:       {task.status}")
    print(f"  STEPS DONE:   {len(task.history)} (cap {task.max_steps})")
    print(f"  ELAPSED:      {elapsed:.1f}s")
    print(f"  FINAL ANSWER: {task.final_answer}")
    print(f"  REPLANS:      {task.plan.notes or '(none)'}")

    memory.close()
    return 0 if task.status == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
