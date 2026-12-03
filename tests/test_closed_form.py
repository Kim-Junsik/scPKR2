"""What the closed-form evidence ridge (src/eval/closed_form.py) and delta_scale --blend
guarantee: unweighted it is virtual.py's LOO ridge, doubles beside a strong member lose
weight, a member never trained contributes nothing, and a blend at beta 0 is the model.

    python -m pytest tests/test_closed_form.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

from src.data.conventions import ConditionNaming  # noqa: E402
from src.eval.baselines import ConditionMeans  # noqa: E402
from src.eval.closed_form import EvidenceRidge  # noqa: E402
from src.train import virtual  # noqa: E402

import delta_scale as ds  # noqa: E402

NAMING = ConditionNaming(control="ctrl", separator="+")
G = 12


def world(seed: int = 0):
    """Cells whose condition means are control + additive effects (+ a masking double)."""
    rng = np.random.default_rng(seed)
    control = rng.random(G) + 1.0
    effect = {"A": rng.normal(0, 3.0, G), "B": rng.normal(0, 0.4, G),
              "C": rng.normal(0, 0.4, G), "D": rng.normal(0, 0.4, G)}
    means = {"ctrl": control, "A+ctrl": control + effect["A"], "C+ctrl": control + effect["C"],
             "D+ctrl": control + effect["D"],
             "A+B": control + effect["A"],            # A hides B entirely
             "B+C": control + effect["B"] + effect["C"],
             "C+D": control + effect["C"] + effect["D"]}
    labels, cells = [], []
    for condition, mean in means.items():
        for _ in range(20):
            labels.append(condition)
            cells.append(mean + rng.normal(0, 0.01, G))
    stats = ConditionMeans(np.asarray(cells), np.asarray(labels, dtype=object), NAMING)
    return stats, effect, [c for c in means if c != "ctrl"]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_unweighted_is_the_loo_ridge():
    stats, _, train = world()
    er = EvidenceRidge(stats, train, weighted=False)
    errors = virtual.leave_one_out(er.X, er.Y)
    assert er.alpha == min(errors, key=errors.get)
    expected = np.linalg.solve(er.X.T @ er.X + er.alpha * np.eye(er.X.shape[1]), er.X.T @ er.Y)
    np.testing.assert_allclose(er.W, expected)


def test_a_double_beside_a_strong_member_loses_weight():
    stats, effect, train = world()
    er = EvidenceRidge(stats, train)
    w = dict(zip(er.train, er.weights))
    assert w["A+ctrl"] == 1.0 and w["C+ctrl"] == 1.0
    assert w["A+B"] < w["B+C"] and w["A+B"] < w["C+D"]
    doubles = [w[c] for c in er.train if NAMING.is_double(c)]
    assert np.mean(doubles) == pytest.approx(1.0)
    # the masked double no longer drags B's effect toward zero
    plain = EvidenceRidge(stats, train, weighted=False)
    assert cos(er.effect("B+ctrl"), effect["B"]) > cos(plain.effect("B+ctrl"), effect["B"])


def test_a_member_never_trained_contributes_nothing():
    stats, _, train = world()
    er = EvidenceRidge(stats, train)
    np.testing.assert_allclose(er.effect("Z+ctrl"), 0.0)
    np.testing.assert_allclose(er.effect("C+Z"), er.effect("C+ctrl"))


def test_blend_at_beta_zero_is_the_model(monkeypatch, capsys):
    rng = np.random.default_rng(1)
    c = rng.random(5) + 1.0
    d = {"names": ["X", "Y", "X+Y"], "labels": ["X", "Y", "X+Y"],
         "genes": np.array([f"g{i}" for i in range(5)]), "c_pred": c, "c_real": c,
         "Mp": c + rng.normal(0, 0.3, (3, 5)), "Mr": c + rng.normal(0, 0.3, (3, 5)),
         "run": "x_f0_s0", "path": "unused"}
    monkeypatch.setattr(ds, "closed_form_effects", lambda d: np.zeros((3, 5)))
    ds.blend_sweep([[(d, float("nan"))]], [0.0, 1.0], [1.0])
    out = capsys.readouterr().out
    lines = {l.split()[0]: l.split()[1] for l in out.splitlines() if l.strip()[:4] in ("0.00", "1.00")}
    model = ds.evaluate(d)
    assert f"{model['mse']:.5f}" in out
    assert "0.00" in lines
