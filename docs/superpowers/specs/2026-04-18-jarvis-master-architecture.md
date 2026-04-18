# Jarvis — Master Architecture

**Date:** 2026-04-18
**Target:** Mac M1 Max, local-first, mostly private
**Status:** Draft for user review

## 1. Goal

A persistent, multi-step, voice-driven AI assistant that can control any application on this Mac at the UI level, executes autonomously against stated objectives, retries its own failures, and escalates to the human only when a retry + self-verification still leaves doubt. Visible surface is an always-on transparent HUD. Invisible surface is a memory-backed agent loop that does not lose context across sessions.

## 2. Non-goals

- Cloud-only operation. The default path is local.
- "Zero hallucination." Mitigated, not eliminated.
- Supporting Windows/Linux in v1.
- Multi-user. Single operator (you).

## 3. Component map

```
┌──────────────────── Transparent HUD (Tauri, click-through) ─────────────────┐
│  mic • current task • last action • pending approvals • notifications       │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │ IPC (UDS)
┌────────────────────────────────────▼────────────────────────────────────────┐
│                        Orchestrator (Hermes Agent)                           │
│   ┌─ Router (classifier) ──► Claude Code / Codex / Grok / local Hermes 4    │
│   ├─ Skill registry (filesystem, skills/ folder)                            │
│   └─ Retry-verify-escalate wrapper around every tool call                   │
└──┬────────────┬────────────┬────────────┬─────────────────┬─────────────────┘
   │            │            │            │                 │
┌──▼──┐  ┌──────▼──────┐ ┌──▼──────────┐ ┌▼──────────────┐ ┌▼───────────────┐
│Voice│  │ Memory      │ │ Verifier +  │ │ Model pool    │ │ Control plane  │
│ I/O │  │ 3-layer     │ │ replay log  │ │ (OpenCode gw) │ │                │
│     │  │ SQLite +    │ │             │ │ Claude/Codex/ │ │ Native (AX/    │
│ STT │  │ LanceDB +   │ │ append-only │ │ Grok/Hermes4  │ │ AppleScript)   │
│ TTS │  │ Obsidian    │ │ JSONL +     │ │ via MLX       │ │ ─► OmniParser  │
│     │  │ vault       │ │ per-action  │ │               │ │    fallback    │
│     │  │             │ │ postcheck   │ │               │ │ ─► Browser-Use │
└─────┘  └─────────────┘ └─────────────┘ └───────────────┘ └────────────────┘
```

## 4. Subsystems (each gets its own spec)

1. **Memory layer** — SQLite (short-term) + LanceDB (semantic) + Obsidian vault watcher. *Spec: `2026-04-18-memory-layer-design.md` (next).*
2. **Verifier + replay log** — append-only JSONL, per-action postcheck, approval escalation rules.
3. **Orchestrator** — thin wrapper around Hermes Agent runtime + router + skill registry.
4. **Control plane** — Accessibility API first, AppleScript/JXA second, OmniParser V2 third, Browser-Use for web.
5. **Voice I/O** — whisper.cpp (STT) + XTTS v2 with your cloned voice (TTS). F5-TTS deferred.
6. **Model pool / gateway** — OpenCode as adapter for Claude Code, Codex, Grok; Hermes 4 MoE on MLX for local.
7. **Transparent HUD** — Tauri + React overlay, click-through, screensaver level.

## 5. Build order

A. Memory → C. Verifier → B. Orchestrator skeleton → E. Control plane → D. Voice → G. HUD.

Rationale: nothing works without memory; nothing *safely* works without the verifier; the orchestrator needs both; the control plane only ships after the safety net exists; voice and HUD are UX polish on a working spine.

## 6. Cross-cutting requirements

- **Retry-verify-escalate contract.** Every tool call conforms to:
  1. Execute. 2. Postcheck (did the state actually change as expected?). 3. If fail, retry once with adjusted params. 4. If still fail, emit an `ask_human` event to the HUD.
- **Approval gates.** Actions tagged `risky` (filesystem writes outside allowlist, shell, network POST, sending messages, clicking buttons labeled "delete/pay/send") require explicit approval via HUD or iPhone push before execution. Non-risky actions execute freely.
- **Replay log.** Every tool call is appended to `~/.jarvis/replay/YYYY-MM-DD.jsonl` with input, output, postcheck result, and latency. Enables debugging and "undo my last action."
- **Skill registry.** Skills live as markdown files under `skills/`. Orchestrator loads them by filename match + embedding. Same shape as Claude Code skills so they port.

## 7. Realism clause

The system will hallucinate sometimes. The retry-verify-escalate contract and the replay log exist so (a) hallucinations get caught before causing damage, and (b) the ones that slip through are recoverable. "No hallucination" is not a design property; "contained, logged, reversible" is.

## 8. Open questions for user

- Is per-action-type approval granularity OK, or do you want one global "autonomous vs confirm-everything" toggle with per-skill overrides?
- iPhone push channel for approvals — ntfy.sh, Pushover, or custom APNs? (ntfy is free/local-runnable; recommended.)
- Voice cloning consent: do you already have a ~10s clean recording of yourself, or should we record one during setup?
