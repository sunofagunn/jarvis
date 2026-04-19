from __future__ import annotations

def _try_import_quartz() -> bool:
    try:
        import Quartz  # noqa: F401
        return True
    except Exception:
        return False

class Presence:
    def __init__(
        self,
        *,
        is_afk_override: bool | None = None,
        _quartz_available: bool | None = None,
    ):
        self.is_afk_override = is_afk_override
        self._quartz = _try_import_quartz() if _quartz_available is None else _quartz_available

    def idle_seconds(self) -> float:
        if not self._quartz:
            return 0.0
        import Quartz
        # CGEventSourceSecondsSinceLastEventType with kCGAnyInputEventType
        return float(Quartz.CGEventSourceSecondsSinceLastEventType(
            Quartz.kCGEventSourceStateHIDSystemState,
            Quartz.kCGAnyInputEventType,
        ))

    def is_afk(self, threshold: float = 60.0) -> bool:
        if self.is_afk_override is not None:
            return self.is_afk_override
        if not self._quartz:
            return False
        return self.idle_seconds() > threshold
