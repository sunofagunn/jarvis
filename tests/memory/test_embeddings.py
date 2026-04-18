import numpy as np
from jarvis.memory.embeddings import Embedder, FakeEmbedder

def test_fake_embedder_deterministic():
    e = FakeEmbedder(dim=8)
    v1 = e.embed("hello")
    v2 = e.embed("hello")
    assert np.allclose(v1, v2)
    assert v1.shape == (8,)

def test_fake_embedder_different_inputs_different_vectors():
    e = FakeEmbedder(dim=8)
    assert not np.allclose(e.embed("a"), e.embed("b"))

def test_embedder_protocol():
    e: Embedder = FakeEmbedder(dim=4)
    out = e.embed_batch(["x", "y"])
    assert out.shape == (2, 4)
