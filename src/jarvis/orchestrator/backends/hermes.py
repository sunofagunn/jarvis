"""Real Nous Hermes Agent backend.

Hermes Agent is CLI-first (not an HTTP daemon in its default config), so this
backend shells out to `hermes chat -q "<prompt>" --provider <p> -m <model>`
— same pattern as ClaudeCodeBackend and CodexBackend. The LLM-provider
credentials used by Hermes live in `~/.hermes/.env` and `~/.hermes/config.yaml`
(installed by the Hermes installer).

Hermes gives you, as the primary orchestrator:
  • persistent sessions with cross-session memory via FTS5 + Honcho
  • the closed learning loop (skills self-create, agent-curated memory)
  • unified LLM routing (xAI/Grok/OpenRouter/Nous/Anthropic/…) under one
    provider switch
  • the "always-on" behaviour the spec described

This backend stays usable even when Hermes is down — runner exceptions
surface as `ok=False` so the control-plane fall-through can continue.
"""
from __future__ import annotations
import os, shutil, subprocess, time
from typing import Callable
from jarvis.orchestrator.agent import AgentRequest, AgentResult

HermesRunner = Callable[[list[str], str], subprocess.CompletedProcess]


def _default_runner(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
    # Hermes CLI reads the query from -q, not stdin — but we still pass stdin_text
    # as a fallback for future-proofing and to satisfy the contract shape we use
    # everywhere else.
    return subprocess.run(
        argv, input=stdin_text, capture_output=True, text=True, timeout=600,
    )


def _require_live(runner: HermesRunner) -> HermesRunner:
    if runner is _default_runner and os.environ.get("JARVIS_LIVE") != "1":
        def blocked(argv: list[str], stdin_text: str) -> subprocess.CompletedProcess:
            raise NotImplementedError(
                "HermesBackend default runner is gated. Set JARVIS_LIVE=1 to shell "
                "out to `hermes chat -q`, or inject runner= for tests."
            )
        return blocked
    return runner


class HermesBackend:
    """Shells out to the Hermes Agent CLI installed at `hermes` (default).

    - `cli_path`: override if `hermes` isn't on PATH (we look under `~/.local/bin/hermes`
      as a fallback).
    - `provider`: Hermes provider tag; `auto` lets Hermes pick by env/config.
    - `model`: model name within the provider (Hermes drops the `openai-compatible/`
      prefix when you pass `-m grok-4-latest`, for example).
    - `runner`: injectable for tests.
    """

    name = "hermes"
    capabilities = frozenset({"chat", "agentic", "memory", "voice", "learning"})

    def __init__(
        self, *,
        cli_path: str = "hermes",
        provider: str = "auto",
        model: str | None = None,
        session_id: str | None = None,
        skills: list[str] | None = None,    # -s flag; preload these skills
        toolsets: list[str] | None = None,  # -t flag
        yolo: bool = True,                  # bypass dangerous-command approval prompts
        timeout_s: float = 600.0,
        runner: HermesRunner | None = None,
        extra_flags: list[str] | None = None,
    ):
        self.cli_path = cli_path
        self.provider = provider
        self.model = model
        self.session_id = session_id
        self.skills = list(skills or [])
        self.toolsets = list(toolsets or [])
        self.yolo = yolo
        self.timeout_s = timeout_s
        self._runner = runner or _default_runner
        self._extra = list(extra_flags or [])

    def _resolve_cli(self) -> str:
        p = shutil.which(self.cli_path)
        if p:
            return p
        # Fallback: hermes installer puts it here on macOS/Linux
        local = os.path.expanduser("~/.local/bin/hermes")
        if os.path.isfile(local):
            return local
        return self.cli_path

    def _argv(self, query: str) -> list[str]:
        argv = [self._resolve_cli(), "chat", "-q", query]
        if self.provider and self.provider != "auto":
            argv += ["--provider", self.provider]
        if self.model:
            argv += ["-m", self.model]
        if self.skills:
            argv += ["-s", ",".join(self.skills)]
        if self.toolsets:
            argv += ["-t", ",".join(self.toolsets)]
        if self.yolo:
            argv += ["--yolo"]
        if self.session_id:
            argv += ["--resume", self.session_id]
        argv += self._extra
        return argv

    def _compose_query(self, req: AgentRequest) -> str:
        parts: list[str] = []
        if req.skills:
            lines = ["Relevant skills:"]
            for s in req.skills:
                lines.append(f"- {s.name}: {s.description}")
            parts.append("\n".join(lines))
        if req.context:
            lines = ["Context:"]
            for r in req.context[:8]:
                lines.append(f"- ({r.fact.kind}) {r.fact.text}")
            parts.append("\n".join(lines))
        parts.append(req.task)
        return "\n\n".join(parts)

    @staticmethod
    def _extract_session_id(stdout: str) -> str | None:
        """Hermes prints 'Resume this session with: hermes --resume <id>'.
        Pull the id out so we can continue the same session on the next turn."""
        import re
        m = re.search(r"hermes --resume\s+(\S+)", stdout or "")
        return m.group(1) if m else None

    @staticmethod
    def _extract_answer(stdout: str) -> str:
        """Hermes chat prints 1-2 boxed panels — a startup banner and the
        answer. Return the CONTENT OF THE LAST `╭─ ⚕ Hermes ─╮` box. If no
        box markers are found, fall back to the body before the 'Resume this
        session' footer.
        """
        lines = stdout.splitlines()
        # Find all box spans: [(start_idx, end_idx), ...]
        spans: list[tuple[int, int]] = []
        start: int | None = None
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if stripped.startswith("╭") and "Hermes" in stripped:
                start = i
            elif stripped.startswith("╰") and start is not None:
                spans.append((start, i))
                start = None
        if spans:
            s, e = spans[-1]   # last box = the answer
            body_lines = [ln.strip(" │").rstrip() for ln in lines[s + 1 : e]]
            joined = "\n".join(body_lines).strip()
            if joined:
                return joined
        # Fallback: return everything before the 'Resume this session' footer
        for i, ln in enumerate(lines):
            if ln.startswith("Resume this session"):
                tail = "\n".join(lines[:i]).strip()
                return tail or stdout.strip()
        return stdout.strip()

    # Thread-local progress callback. Set before run() to receive line events.
    # Not thread-safe for concurrent runs of the same backend; fine for our
    # executor which dispatches steps sequentially.
    _on_progress_line = None

    def set_progress_listener(self, cb):
        """Register a callback invoked for every meaningful output line from
        Hermes. Receives a dict with {kind, raw, ...}. Pass None to clear."""
        self._on_progress_line = cb

    def _classify_line(self, line: str) -> dict | None:
        """Parse a Hermes stdout line into a structured progress event.

        Recognises:
          - Tool calls:  '┊ 🌐 navigate  url  4.2s' → kind='tool_call'
          - Status:      'Initializing agent...', 'Query: ...' → kind='status'
          - Final body:  lines inside the last ╭─ Hermes ─╮ box → kind='answer'
          - Session id:  'hermes --resume <id>' → kind='session'
          - Box borders: ╭/╰ → ignored (returned None)
        """
        import re
        raw = line.rstrip()
        if not raw:
            return None
        stripped = raw.strip(" │╭╰─")
        # tool call: '┊ <emoji> <name>  <args>  <duration>'
        m = re.match(r"^\s*┊\s+(\S+)\s+(\S+)\s+(.*?)\s+(\d+(?:\.\d+)?)s\s*$", raw)
        if m:
            emoji, name, args, dur = m.group(1), m.group(2), m.group(3), m.group(4)
            return {"kind": "tool_call", "tool": name, "emoji": emoji,
                    "args": args.strip(), "duration_s": float(dur), "raw": raw}
        # session id
        m = re.search(r"hermes --resume\s+(\S+)", raw)
        if m:
            return {"kind": "session", "session_id": m.group(1), "raw": raw}
        if raw.startswith("Query:"):
            return {"kind": "status", "text": "prompt received", "raw": raw}
        if raw.startswith("Initializing agent"):
            return {"kind": "status", "text": "initializing agent", "raw": raw}
        if raw.startswith("Resume this session"):
            return None
        if raw.startswith("Session:") or raw.startswith("Duration:") or raw.startswith("Messages:"):
            return {"kind": "status", "text": stripped, "raw": raw}
        # answer body — anything inside the Hermes panel that's not a border
        return {"kind": "answer_line", "text": stripped, "raw": raw}

    def run(self, req: AgentRequest) -> AgentResult:
        import sys, os as _os
        query = self._compose_query(req)
        runner = _require_live(self._runner)
        argv = self._argv(query)
        t0 = time.perf_counter()
        debug = _os.environ.get("JARVIS_DEBUG_HERMES") == "1"

        # Streaming path — only when a listener is set AND we have the default
        # runner (tests inject runner=fake and keep the blocking path).
        if self._on_progress_line is not None and self._runner is _default_runner:
            return self._run_streaming(argv, query, t0, debug)
        try:
            cp = runner(argv, query)
        except subprocess.TimeoutExpired:
            return AgentResult(ok=False, reason="timeout",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        except FileNotFoundError as e:
            return AgentResult(ok=False, reason=f"hermes CLI not found: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        except NotImplementedError:
            raise
        except Exception as e:
            return AgentResult(ok=False, reason=f"{type(e).__name__}: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if debug:
            print(f"[hermes-backend] argv={argv}", file=sys.stderr, flush=True)
            print(f"[hermes-backend] rc={cp.returncode} stderr_len={len(cp.stderr or '')} stdout_len={len(cp.stdout or '')} latency={latency_ms}ms", file=sys.stderr, flush=True)
            if cp.stderr:
                print(f"[hermes-backend] stderr head: {cp.stderr[:400]!r}", file=sys.stderr, flush=True)
            if cp.stdout:
                print(f"[hermes-backend] stdout head: {cp.stdout[:400]!r}", file=sys.stderr, flush=True)
        if cp.returncode != 0:
            # Hermes often writes errors to STDOUT (not stderr). Check both.
            reason = ((cp.stderr or "").strip()
                      or (cp.stdout or "").strip()
                      or f"exit code {cp.returncode}")
            return AgentResult(ok=False, reason=reason[:500], latency_ms=latency_ms)
        answer = self._extract_answer(cp.stdout or "")
        # Parse + store the session id so a subsequent call can continue it.
        sid = self._extract_session_id(cp.stdout or "")
        if sid:
            self.session_id = sid
        if not answer:
            hint = ""
            if cp.stderr:
                hint = f" stderr: {cp.stderr.strip()[:200]}"
            elif cp.stdout:
                hint = f" stdout: {cp.stdout.strip()[:200]}"
            return AgentResult(ok=False, reason=f"empty Hermes output.{hint}",
                               latency_ms=latency_ms)
        tools = [f"hermes:{self.provider}" + (f":{self.model}" if self.model else "")]
        if sid:
            tools.append(f"session:{sid}")
        return AgentResult(
            ok=True, output=answer, used_tools=tools, latency_ms=latency_ms,
        )

    def _run_streaming(self, argv: list[str], stdin_text: str,
                       t0: float, debug: bool) -> AgentResult:
        """Popen-based streaming path. Reads stdout line by line, classifies
        each line, invokes on_progress_line for every meaningful event, and
        accumulates stdout for final answer extraction at the end."""
        import os as _os, sys, threading
        gated = (os.environ.get("JARVIS_LIVE") != "1"
                 and self._runner is _default_runner)
        if gated:
            return AgentResult(ok=False, reason="JARVIS_LIVE!=1 gate",
                               latency_ms=0)
        try:
            proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1,
            )
        except FileNotFoundError as e:
            return AgentResult(ok=False, reason=f"hermes CLI not found: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))

        proc.stdin.write(stdin_text)
        try:
            proc.stdin.close()
        except Exception:
            pass

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _pump_stderr():
            try:
                for ln in proc.stderr:
                    stderr_lines.append(ln)
            except Exception:
                pass
        t_err = threading.Thread(target=_pump_stderr, daemon=True)
        t_err.start()

        cb = self._on_progress_line
        try:
            for raw in proc.stdout:
                stdout_lines.append(raw)
                evt = self._classify_line(raw)
                if evt is None:
                    continue
                if cb is not None:
                    try:
                        cb(evt)
                    except Exception:
                        pass
                if debug:
                    print(f"[hermes-stream] {evt.get('kind')}: {evt.get('raw','')[:200]}",
                          file=sys.stderr, flush=True)
        except Exception as e:
            return AgentResult(ok=False, reason=f"stream error: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        rc = proc.wait(timeout=self.timeout_s)
        t_err.join(timeout=2)

        latency_ms = int((time.perf_counter() - t0) * 1000)
        full_stdout = "".join(stdout_lines)
        full_stderr = "".join(stderr_lines)
        if rc != 0:
            reason = (full_stderr.strip() or full_stdout.strip()
                      or f"exit code {rc}")
            return AgentResult(ok=False, reason=reason[:500],
                               latency_ms=latency_ms)
        answer = self._extract_answer(full_stdout)
        sid = self._extract_session_id(full_stdout)
        if sid:
            self.session_id = sid
        tools = [f"hermes:{self.provider}" + (f":{self.model}" if self.model else "")]
        if sid:
            tools.append(f"session:{sid}")
        if not answer:
            return AgentResult(ok=False, reason="empty Hermes output",
                               latency_ms=latency_ms, used_tools=tools)
        return AgentResult(ok=True, output=answer, used_tools=tools,
                           latency_ms=latency_ms)
