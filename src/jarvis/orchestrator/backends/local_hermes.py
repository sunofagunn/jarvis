from __future__ import annotations
import inspect, os, time
from typing import Callable
from jarvis.orchestrator.agent import AgentRequest, AgentResult

Generate = Callable[..., str]

_DEFAULT_MODEL = "NousResearch/Hermes-4-35B-A3B"

def _try_import_mlx() -> bool:
    try:
        import mlx_lm  # noqa: F401
        return True
    except Exception:
        return False

class LocalHermesBackend:
    """Real local Hermes-4 (MLX) backend.

    - `generate`: injectable `(prompt) -> str` (sync). Tests pass fakes.
    - Default path lazy-loads `mlx-lm` and the Hermes-4 weights on first call.
      Gated by JARVIS_LIVE=1 AND mlx-lm installed; both checks produce
      actionable NotImplementedError messages when missing.
    - `max_tokens`: forwarded to generators that accept it via kwargs.
    """

    name = "local_hermes"
    capabilities = frozenset({"offline", "private", "chat"})

    def __init__(
        self, *,
        model: str = _DEFAULT_MODEL,
        max_tokens: int = 1024,
        generate: Generate | None = None,
        _mlx_available: bool | None = None,
    ):
        self.model_name = model
        self.max_tokens = max_tokens
        self._custom_generate = generate
        self._mlx_available = _mlx_available if _mlx_available is not None else _try_import_mlx()
        self._loaded_model = None
        self._loaded_tokenizer = None

    def _compose_prompt(self, req: AgentRequest) -> str:
        parts: list[str] = []
        if req.skills:
            lines = ["Relevant skills:"]
            for s in req.skills:
                lines.append(f"- {s.name}: {s.description}")
            parts.append("\n".join(lines))
        if req.context:
            lines = ["Context:"]
            for r in req.context[:6]:
                lines.append(f"- ({r.fact.kind}) {r.fact.text}")
            parts.append("\n".join(lines))
        parts.append(req.task)
        return "\n\n".join(parts)

    def _default_generate(self, prompt: str, *, max_tokens: int | None = None) -> str:
        if os.environ.get("JARVIS_LIVE") != "1":
            raise NotImplementedError(
                "LocalHermesBackend default generator is gated. Set JARVIS_LIVE=1 "
                "and install the MLX extra (pip install -e '.[mlx]') to run Hermes-4 "
                "locally, or inject generate= for tests."
            )
        if not self._mlx_available:
            raise NotImplementedError(
                "mlx_lm is not installed. Install it via: pip install -e '.[mlx]' "
                "(brings mlx + mlx-lm into the environment)."
            )
        # Lazy-load the model once per backend instance.
        if self._loaded_model is None:
            import mlx_lm
            model, tokenizer = mlx_lm.load(self.model_name)
            self._loaded_model = model
            self._loaded_tokenizer = tokenizer
        import mlx_lm
        out = mlx_lm.generate(
            self._loaded_model, self._loaded_tokenizer,
            prompt=prompt, max_tokens=max_tokens or self.max_tokens, verbose=False,
        )
        return str(out)

    def _call_generate(self, prompt: str) -> str:
        gen = self._custom_generate or self._default_generate
        # Forward max_tokens if the generator accepts it.
        sig = None
        try:
            sig = inspect.signature(gen)
        except (TypeError, ValueError):
            pass
        kwargs: dict = {}
        if sig is not None:
            params = sig.parameters
            if "max_tokens" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                kwargs["max_tokens"] = self.max_tokens
        return gen(prompt, **kwargs)

    def run(self, req: AgentRequest) -> AgentResult:
        prompt = self._compose_prompt(req)
        t0 = time.perf_counter()
        try:
            out = self._call_generate(prompt)
        except NotImplementedError:
            raise
        except Exception as e:
            return AgentResult(ok=False, reason=f"{type(e).__name__}: {e}",
                               latency_ms=int((time.perf_counter() - t0) * 1000))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if not isinstance(out, str) or not out.strip():
            return AgentResult(ok=False, reason="empty output from local model",
                               latency_ms=latency_ms)
        return AgentResult(
            ok=True, output=out.strip(),
            used_tools=[f"local_hermes:{self.model_name}"],
            latency_ms=latency_ms,
        )
