# tests/voice/test_acceptance.py
from datetime import datetime, timezone
from pathlib import Path
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder
from jarvis.verifier import EscalationBus, ReplayLog, VerifierRuntime, Presence
from jarvis.orchestrator import Orchestrator, Router, SkillRegistry, FakeAgent
from jarvis.voice import (
    VoiceLoop, ClipStore, FakeMic, FakeSTT, FakeTTS,
    VoiceProfileBuilder, AudioClip,
)
from jarvis.voice.tts import _minimal_wav_header

def test_end_to_end_voice_round_trip_and_profile_rebuild(tmp_path):
    mem = Memory(tmp_path / "s.db", tmp_path / "l", tmp_path / "v",
                 embedder=FakeEmbedder(dim=8), autostart_watcher=False)
    bus = EscalationBus()
    verifier = VerifierRuntime(replay=ReplayLog(tmp_path / "r"), bus=bus,
                               presence=Presence(is_afk_override=False),
                               mode_provider=lambda: "autonomous")
    agents = {n: FakeAgent(name=n, capabilities=set(), canned_output=f"{n} answered")
              for n in ["hermes","claude_code","codex","grok","local_hermes"]}
    skills = SkillRegistry(tmp_path / "skills"); skills.scan()
    orch = Orchestrator(memory=mem, verifier=verifier, router=Router(),
                        agents=agents, skills=skills)

    store = ClipStore(db_path=tmp_path / "clips.db",
                      clips_root=tmp_path / "clipsdir")

    wav = _minimal_wav_header(1000) + b"\x00" * 2000
    clip = AudioClip(id="c1", path="c1.wav", duration_s=10.0,
                     sample_rate=16000, captured_at=datetime.now(timezone.utc),
                     snr_db=22.0, vad_ratio=0.9)
    store.save(clip, wav)

    mic = FakeMic(clips=[clip])
    stt = FakeSTT(canned={"c1": "refactor auth.py"})
    tts = FakeTTS()
    loop = VoiceLoop(mic=mic, stt=stt, tts=tts, orchestrator=orch,
                     clip_store=store, memory=mem)

    out = loop.one_shot()
    assert out["transcript"].text == "refactor auth.py"
    assert out["agent_result"].ok
    assert "claude_code" in out["agent_result"].output

    # Add two more clean clips so the profile builder has something real to chew on
    for i in range(2):
        c = AudioClip(id=f"c{i+2}", path=f"c{i+2}.wav", duration_s=10.0,
                      sample_rate=16000, captured_at=datetime.now(timezone.utc),
                      snr_db=20.0 + i, vad_ratio=0.85)
        store.save(c, wav)

    profile = VoiceProfileBuilder().build(
        clips_root=tmp_path / "clipsdir",
        profile_root=tmp_path / "profile",
        clip_store=store, top_n=3,
    )
    assert Path(profile.embedding_path).exists()
    assert profile.sample_hours > 0
    assert len(profile.source_clip_ids) == 3
    mem.close()

def test_delete_clip_removes_from_profile_input(tmp_path):
    store = ClipStore(db_path=tmp_path / "s.db", clips_root=tmp_path / "c")
    wav = _minimal_wav_header(500) + b"\x00" * 1000
    from datetime import datetime, timezone
    for i in range(3):
        store.save(AudioClip(id=f"c{i}", path=f"c{i}.wav",
                             duration_s=5.0, sample_rate=16000,
                             captured_at=datetime.now(timezone.utc),
                             snr_db=20.0, vad_ratio=0.8), wav)
    store.mark_deleted("c1")
    profile = VoiceProfileBuilder().build(
        clips_root=tmp_path / "c",
        profile_root=tmp_path / "p",
        clip_store=store, top_n=5,
    )
    assert "c1" not in profile.source_clip_ids
    assert set(profile.source_clip_ids) == {"c0", "c2"}
