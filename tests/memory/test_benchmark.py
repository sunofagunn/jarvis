# tests/memory/test_benchmark.py
import time
from jarvis.memory.facade import Memory
from jarvis.memory.embeddings import FakeEmbedder

def test_single_call_throughput(tmp_state_dir):
    """200 single-call writes + 200 single-call queries under 15s (real-world agent loop).

    ~35ms LanceDB FFI overhead per call is the floor; this confirms the single-call
    path stays inside a budget a live agent would tolerate.
    """
    m = Memory(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        vault_path=tmp_state_dir / "vault",
        embedder=FakeEmbedder(dim=64),
        autostart_watcher=False,
    )
    t0 = time.perf_counter()
    for i in range(200):
        m.remember(f"fact number {i} about topic {i % 20}", kind="fact")
    writes = time.perf_counter() - t0
    t1 = time.perf_counter()
    for i in range(200):
        m.recall(f"topic {i % 20}", k=3)
    queries = time.perf_counter() - t1
    m.close()
    total = writes + queries
    assert total < 15.0, f"total={total:.2f}s (writes={writes:.2f}s queries={queries:.2f}s)"

def test_bulk_write_throughput(tmp_state_dir):
    """1000 facts via batch_upsert under 2s (bulk ingest path)."""
    from jarvis.memory.models import Fact
    m = Memory(
        state_db=tmp_state_dir / "state.db",
        lance_path=tmp_state_dir / "lance",
        vault_path=tmp_state_dir / "vault",
        embedder=FakeEmbedder(dim=64),
        autostart_watcher=False,
    )
    facts = [Fact(text=f"bulk fact {i} topic {i % 50}", kind="fact") for i in range(1000)]
    t0 = time.perf_counter()
    m.semantic.batch_upsert(facts)
    elapsed = time.perf_counter() - t0
    m.close()
    assert elapsed < 2.0, f"batch_upsert of 1000 took {elapsed:.2f}s"
