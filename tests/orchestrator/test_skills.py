# tests/orchestrator/test_skills.py
from jarvis.orchestrator.skills import SkillRegistry

def _make_skill(root, name, triggers, body="body text"):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    fm_triggers = "[" + ", ".join(triggers) + "]"
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: desc for {name}\ntriggers: {fm_triggers}\n---\n{body}"
    )
    return d

def test_scan_parses_frontmatter(tmp_path):
    _make_skill(tmp_path, "grep_skill", ["grep", "search"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert len(reg.skills) == 1
    s = reg.skills[0]
    assert s.name == "grep_skill" and "grep" in s.triggers

def test_match_by_trigger(tmp_path):
    _make_skill(tmp_path, "grep_skill", ["grep", "search"])
    _make_skill(tmp_path, "brew_skill", ["brew", "install"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    hits = reg.match("please grep the logs")
    assert hits and hits[0].name == "grep_skill"

def test_match_returns_empty_when_no_skills(tmp_path):
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert reg.match("anything") == []

def test_match_k_caps_results(tmp_path):
    for i in range(5):
        _make_skill(tmp_path, f"s{i}", ["common"])
    reg = SkillRegistry(tmp_path)
    reg.scan()
    assert len(reg.match("common", k=2)) == 2
