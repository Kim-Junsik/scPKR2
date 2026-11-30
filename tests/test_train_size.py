"""What scripts/train_size.py guarantees about its size and its verdict.

    python -m pytest tests/test_train_size.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from train_size import condition_row, moments, pooled, verdict  # noqa: E402


def rows_at(factor: float, n_real: int, seed: int = 0, count: int = 60) -> list[dict]:
    """Conditions whose prediction is exactly `factor` times the true effect."""
    rng = np.random.default_rng(seed)
    control = moments(rng.normal(0.0, 0.25, size=(6000, 400)))
    out = []
    for _ in range(count):
        effect = rng.normal(0.0, 0.12, size=400)
        cells = effect + rng.normal(0.0, 0.25, size=(n_real, 400))
        out.append(condition_row(factor * effect, moments(cells), control))
    return out


@pytest.mark.parametrize("factor", [0.7, 1.0, 1.3])
@pytest.mark.parametrize("n_real", [30, 800])
def test_size_is_recovered_whatever_the_cell_count(factor, n_real):
    result = pooled(rows_at(factor, n_real))
    assert abs(result["size"] - factor) < 0.03
    assert abs(result["cos"] - 1.0) < 0.03
    assert abs(result["s*"] - 1.0 / factor) < 0.03


def test_without_the_correction_few_cells_would_look_too_small():
    rows = rows_at(1.0, 30)
    uncorrected = [np.sqrt(r["P2"] / (r["D2"] + 400 * 0.25 ** 2 * (1 / 30 + 1 / 6000)))
                   for r in rows]
    assert np.mean(uncorrected) < 0.95
    assert abs(pooled(rows)["size"] - 1.0) < 0.03


def test_an_effect_below_the_noise_is_marked_unusable():
    rng = np.random.default_rng(1)
    control = moments(rng.normal(0.0, 1.0, size=(6000, 400)))
    noise_only = moments(rng.normal(0.0, 1.0, size=(30, 400)))
    assert not condition_row(np.ones(400), noise_only, control)["usable"]


@pytest.mark.parametrize("train,held,letter", [
    (0.85, 0.80, "A"), (0.899, 0.99, "A"), (0.97, 0.85, "B"), (0.95, 0.899, "B"),
    (0.92, 0.80, "undecided"), (0.97, 0.95, "undecided"), (float("nan"), 0.8, "undecided")])
def test_the_verdict_follows_the_rule_in_the_header(train, held, letter):
    assert verdict(train, held).startswith(letter)
