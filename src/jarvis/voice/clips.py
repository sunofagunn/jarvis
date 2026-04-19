# src/jarvis/voice/clips.py
from __future__ import annotations
import sqlite3
from datetime import datetime
from pathlib import Path
from jarvis.voice.models import AudioClip

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS voice_clips (
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  duration_s REAL NOT NULL,
  sample_rate INTEGER NOT NULL,
  captured_at TEXT NOT NULL,
  snr_db REAL,
  vad_ratio REAL,
  transcript_id TEXT,
  kept INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS ix_voice_clips_snr ON voice_clips(kept, snr_db DESC);
"""

class ClipStore:
    def __init__(self, *, db_path: str | Path, clips_root: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clips_root = Path(clips_root)
        self.clips_root.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def save(self, clip: AudioClip, wav_bytes: bytes) -> None:
        target = self.clips_root / clip.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(wav_bytes)
        self.conn.execute(
            "INSERT OR REPLACE INTO voice_clips"
            "(id,path,duration_s,sample_rate,captured_at,snr_db,vad_ratio,transcript_id,kept)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (clip.id, clip.path, clip.duration_s, clip.sample_rate,
             clip.captured_at.isoformat(), clip.snr_db, clip.vad_ratio,
             clip.transcript_id, int(clip.kept)),
        )

    def _row_to_clip(self, r: sqlite3.Row) -> AudioClip:
        return AudioClip(
            id=r["id"], path=r["path"],
            duration_s=r["duration_s"], sample_rate=r["sample_rate"],
            captured_at=datetime.fromisoformat(r["captured_at"]),
            snr_db=r["snr_db"], vad_ratio=r["vad_ratio"],
            transcript_id=r["transcript_id"], kept=bool(r["kept"]),
        )

    def get(self, clip_id: str) -> AudioClip | None:
        row = self.conn.execute("SELECT * FROM voice_clips WHERE id=?", (clip_id,)).fetchone()
        return self._row_to_clip(row) if row else None

    def list_kept(self, *, since: datetime | None = None,
                  min_snr_db: float = 10.0, min_vad_ratio: float = 0.6) -> list[AudioClip]:
        q = ("SELECT * FROM voice_clips WHERE kept=1 "
             "AND (snr_db IS NOT NULL AND snr_db >= ?) "
             "AND (vad_ratio IS NOT NULL AND vad_ratio >= ?)")
        params: list = [min_snr_db, min_vad_ratio]
        if since is not None:
            q += " AND captured_at >= ?"
            params.append(since.isoformat())
        q += " ORDER BY snr_db DESC"
        rows = self.conn.execute(q, params).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def top_clean(self, n: int = 30) -> list[AudioClip]:
        rows = self.conn.execute(
            "SELECT * FROM voice_clips WHERE kept=1 "
            "AND snr_db IS NOT NULL AND vad_ratio IS NOT NULL "
            "AND snr_db >= 10.0 AND vad_ratio >= 0.6 "
            "ORDER BY snr_db DESC LIMIT ?", (n,)
        ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def mark_deleted(self, clip_id: str) -> None:
        self.conn.execute("UPDATE voice_clips SET kept=0 WHERE id=?", (clip_id,))
