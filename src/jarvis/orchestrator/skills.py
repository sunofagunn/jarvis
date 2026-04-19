# src/jarvis/orchestrator/skills.py
from __future__ import annotations
from pathlib import Path
from jarvis.orchestrator.agent import SkillMeta

def _parse_skill_md(path: Path) -> SkillMeta | None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if not raw.startswith("---\n"):
        return None
    end = raw.find("\n---", 4)
    if end == -1:
        return None
    fm = raw[4:end]
    body = raw[end + 4:].lstrip("\n")
    fields: dict[str, object] = {}
    for line in fm.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k == "triggers":
            v = v.strip("[]")
            fields[k] = [t.strip() for t in v.split(",") if t.strip()]
        elif k == "compatible_backends":
            v = v.strip("[]")
            fields[k] = [t.strip() for t in v.split(",") if t.strip()] or None
        else:
            fields[k] = v
    if "name" not in fields:
        return None
    return SkillMeta(
        name=str(fields["name"]),
        description=str(fields.get("description", "")),
        triggers=fields.get("triggers", []) or [],
        compatible_backends=fields.get("compatible_backends"),
        body=body,
        path=str(path),
    )

class SkillRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.skills: list[SkillMeta] = []

    def scan(self) -> None:
        self.skills = []
        for md in self.root.rglob("SKILL.md"):
            s = _parse_skill_md(md)
            if s:
                self.skills.append(s)

    def match(self, prompt: str, k: int = 5) -> list[SkillMeta]:
        prompt_l = prompt.lower()
        scored: list[tuple[float, SkillMeta]] = []
        for s in self.skills:
            score = 0.0
            for t in s.triggers:
                if t.lower() in prompt_l:
                    score += 1.0
            if score > 0:
                scored.append((score, s))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [s for _, s in scored[:k]]
