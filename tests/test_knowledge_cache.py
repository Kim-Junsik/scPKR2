"""What the STRING embedding cache (src/data/knowledge.py) guarantees: the cached result is
exactly the computed one, a second process reads it from disk instead of recomputing, and a
changed input is recomputed.

    python -m pytest tests/test_knowledge_cache.py -v
"""

from __future__ import annotations

import gzip
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import knowledge as kn  # noqa: E402


def fake_string(directory, extra: bool = False) -> None:
    rng = np.random.default_rng(0)
    proteins = [f"9606.P{i:03d}" for i in range(40)]
    with gzip.open(directory / "string_info.txt.gz", "wt", encoding="utf-8") as handle:
        handle.write("#string_protein_id\tpreferred_name\n")
        for i, p in enumerate(proteins):
            handle.write(f"{p}\tGENE{i}\n")
    with gzip.open(directory / "string_links.txt.gz", "wt", encoding="utf-8") as handle:
        handle.write("protein1 protein2 combined_score\n")
        for i in range(40):
            for j in rng.choice(40, size=4, replace=False):
                if i != j:
                    handle.write(f"{proteins[i]} {proteins[j]} {rng.integers(600, 999)}\n")
        if extra:
            handle.write(f"{proteins[0]} {proteins[39]} 990\n")


@pytest.fixture(autouse=True)
def fresh_memory():
    kn._STRING_CACHE.clear()
    yield
    kn._STRING_CACHE.clear()


def test_cached_equals_computed_and_disk_is_reused(tmp_path, monkeypatch):
    fake_string(tmp_path)
    computed = kn._compute_string_embedding(str(tmp_path), 700, 4)
    first = kn.string_embedding(str(tmp_path), 700, 4)
    assert first[0] == computed[0] and np.array_equal(first[1], computed[1])
    assert os.path.exists(tmp_path / "embedding_s700_d4.npz")

    kn._STRING_CACHE.clear()  # a new process: only the disk cache is left
    monkeypatch.setattr(kn, "_compute_string_embedding",
                        lambda *a: pytest.fail("recomputed despite the disk cache"))
    again = kn.string_embedding(str(tmp_path), 700, 4)
    assert again[0] == computed[0] and np.array_equal(again[1], computed[1])


def test_returned_arrays_are_copies(tmp_path):
    fake_string(tmp_path)
    names, vectors = kn.string_embedding(str(tmp_path), 700, 4)
    vectors[:] = 0.0
    names.append("X")
    names2, vectors2 = kn.string_embedding(str(tmp_path), 700, 4)
    assert "X" not in names2 and np.abs(vectors2).sum() > 0


def test_a_changed_input_is_recomputed(tmp_path):
    fake_string(tmp_path)
    kn.string_embedding(str(tmp_path), 700, 4)
    kn._STRING_CACHE.clear()
    fake_string(tmp_path, extra=True)
    os.utime(tmp_path / "string_links.txt.gz", ns=(1, 1))  # a different mtime for sure
    expected = kn._compute_string_embedding(str(tmp_path), 700, 4)
    got = kn.string_embedding(str(tmp_path), 700, 4)
    assert np.array_equal(got[1], expected[1])
