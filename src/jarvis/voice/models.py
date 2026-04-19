# src/jarvis/voice/models.py
from __future__ import annotations
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

class AudioClip(BaseModel):
    id: str
    path: str
    duration_s: float
    sample_rate: int
    captured_at: datetime
    snr_db: float | None = None
    vad_ratio: float | None = None
    transcript_id: str | None = None
    kept: bool = True

class Transcript(BaseModel):
    id: str
    text: str
    language: str = "en"
    clip_id: str | None = None
    confidence: float = 0.0

class VoiceProfile(BaseModel):
    id: str
    built_at: datetime
    source_clip_ids: list[str] = Field(default_factory=list)
    embedding_path: str
    sample_hours: float
    notes: str = ""

CaptureKind = Literal["speech_start", "speech_end", "silence", "error"]

class CaptureEvent(BaseModel):
    kind: CaptureKind
    at: datetime
    clip: AudioClip | None = None
    error: str | None = None
