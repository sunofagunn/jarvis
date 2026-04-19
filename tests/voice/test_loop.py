# tests/voice/test_loop.py
from datetime import datetime, timezone
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import EscalationBus, ReplayLog, VerifierRuntime, Presence
from jarvis.orchestrator import Orchestrator, Router, SkillRegistry, FakeAgent
from jarvis.voice.capture import FakeMic
from jarvis.voice.clips import ClipStore
from jarvis.voice.loop import VoiceLoop
from jarvis.voice.models import AudioClip
from jarvis.voice.stt import FakeSTT
from jarvis.voice.tts import FakeTTS

def _clip(id, *, snr=20.0):
    return AudioClip(id=id, path=id + ".wav", duration_s=2.0, sample_rate=16000,
                     captured_at=datetime.now(timezone.utc),
                     snr_db=snr, vad_ratio=0.8)

def _build(tmp):
    mem = Memory(tmp / "s.db", tmp / "l", tmp / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    verifier = VerifierRuntime(replay=ReplayLog(tmp / "r"), bus=bus,
                               presence=Presence(is_afk_override=False),
                               mode_provider=lambda: "autonomous",
                               approval_timeout=0.2, ask_human_timeout=0.2)
    agents = {n: FakeAgent(name=n, capabilities=set(), canned_output=f"{n} answered")
              for n in ["hermes","claude_code","codex","grok","local_hermes"]}
    skills = SkillRegistry(tmp / "skills"); skills.scan()
    orch = Orchestrator(memory=mem, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)
    store = ClipStore(db_path=tmp / "clips.db", clips_root=tmp / "clipsdir")
    return mem, orch, store, bus

def test_one_shot_full_round_trip(tmp_path):
    from jarvis.voice.tts import _minimal_wav_header
    wav = _minimal_wav_header(1000) + b"\x00" * 2000
    mem, orch, store, _ = _build(tmp_path)
    store.save(_clip("c1"), wav)
    mic = FakeMic(clips=[_clip("c1")])
    stt = FakeSTT(canned={"c1": "latest btc price"})
    tts = FakeTTS()
    loop = VoiceLoop(mic=mic, stt=stt, tts=tts, orchestrator=orch,
                     clip_store=store, memory=mem)
    out = loop.one_shot()
    assert out["transcript"].text == "latest btc price"
    assert out["agent_result"].ok is True
    assert "grok" in out["agent_result"].output
    assert isinstance(out["wav_out_bytes"], bytes) and len(out["wav_out_bytes"]) > 44  # > header
    # memory tagged
    hits = mem.recall("grok answered", k=3)
    assert any("voice" in (h.fact.tags or []) for h in hits)
    mem.close()

def test_one_shot_writes_transcript_id_to_clip(tmp_path):
    from jarvis.voice.tts import _minimal_wav_header
    wav = _minimal_wav_header(1000) + b"\x00" * 2000
    mem, orch, store, _ = _build(tmp_path)
    store.save(_clip("c2"), wav)
    mic = FakeMic(clips=[_clip("c2")])
    stt = FakeSTT(canned={"c2": "open chrome"})
    loop = VoiceLoop(mic=mic, stt=stt, tts=FakeTTS(),
                     orchestrator=orch, clip_store=store, memory=mem)
    loop.one_shot()
    c = store.get("c2")
    assert c and c.transcript_id is not None
    mem.close()

def test_one_shot_without_memory_ok(tmp_path):
    from jarvis.voice.tts import _minimal_wav_header
    wav = _minimal_wav_header(500) + b"\x00" * 1000
    _, orch, store, _ = _build(tmp_path)
    store.save(_clip("c3"), wav)
    mic = FakeMic(clips=[_clip("c3")])
    stt = FakeSTT(canned={"c3": "brainstorm"})
    loop = VoiceLoop(mic=mic, stt=stt, tts=FakeTTS(), orchestrator=orch,
                     clip_store=store, memory=None)
    out = loop.one_shot()
    assert out["transcript"].text == "brainstorm"
    assert out["agent_result"].ok
