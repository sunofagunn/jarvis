from jarvis.verifier.presence import Presence

def test_override_afk():
    p = Presence(is_afk_override=True)
    assert p.is_afk(threshold=60) is True
    p = Presence(is_afk_override=False)
    assert p.is_afk(threshold=60) is False

def test_when_quartz_unavailable_default_present(monkeypatch):
    p = Presence(_quartz_available=False)
    assert p.is_afk(threshold=60) is False
