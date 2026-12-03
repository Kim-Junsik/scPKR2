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
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")]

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
    monkeypatch.setattr(ds, "closed_form_effects",
                        lambda d, alpha=None: (np.zeros((3, 5)), np.ones(3, dtype=bool)))
    ds.blend_sweep([[(d, float("nan"))]], [0.0, 1.0], [1.0])
    out = capsys.readouterr().out
    lines = {l.split()[0]: l.split()[1] for l in out.splitlines() if l.strip()[:4] in ("0.00", "1.00")}
    model = ds.evaluate(d)
    assert f"{model['mse']:.5f}" in out
    assert "0.00" in lines


def test_the_weights_are_iterated_to_their_fixed_point():
    stats, _, train = world()
    er = EvidenceRidge(stats, train)
    assert er.rounds >= 1
    np.testing.assert_allclose(er.evidence_weights(er.W), er.weights, atol=1e-5)
    once = EvidenceRidge(stats, train, max_rounds=1)
    assert once.rounds == 1


def test_coverage_and_the_vocabulary_table():
    stats, _, train = world()
    er = EvidenceRidge(stats, train)
    assert er.covered("A+B") and er.covered("B+ctrl") and not er.covered("C+Z")
    assert er.unmeasured("A+B") and not er.unmeasured("A+C")   # B is never given alone
    W, known = er.table(["B", "Z", "A"])
    np.testing.assert_allclose(W[0], er.W[er.index["B"]])
    np.testing.assert_allclose(W[1], 0.0)
    assert known.tolist() == [True, False, True]


# ------------------------------------------------- the blend inside the model (eval.closed_form)

def blended_pair(beta: float, scale: float = 1.0):
    import torch

    from test_generator import build, train_like

    plain = build([f"eval.effect_scale={scale}", "model.hurdle_gate=soft"])
    torch.manual_seed(7)
    train_like(plain)
    mixed = build([f"eval.effect_scale={scale}", f"eval.closed_form={beta}",
                   "model.hurdle_gate=soft"])
    mixed.load_state_dict(plain.state_dict())
    unscaled = build(["model.hurdle_gate=soft"])
    unscaled.load_state_dict(plain.state_dict())
    return plain, mixed, unscaled


def sparse_cells(n: int = 400, seed: int = 0):
    """Control cells most of which do not express most genes, as in the data."""
    import torch

    from test_modulation import N_GENES

    g = torch.Generator().manual_seed(seed)
    values = torch.rand(n, N_GENES, generator=g) * 3.0
    return values * (torch.rand(n, N_GENES, generator=g) < 0.3)


def test_the_model_blend_is_the_formula_cell_by_cell():
    import torch

    from test_modulation import N_GENES

    _, mixed, unscaled = blended_pair(0.75, scale=1.2)
    P = mixed.n_perturbations
    effects = torch.randn(P, N_GENES) * 0.2
    x = sparse_cells()
    control = x.mean(dim=0)
    mixed.attach_closed_form(effects, torch.ones(P, dtype=torch.bool), control)
    with torch.no_grad():
        mu = unscaled.predict(x, [1, 3])
        got = mixed.predict(x, [1, 3])
    C = effects[[1, 3]].sum(0)
    delta = torch.where(C < 0, x * (C / control).clamp(min=-1.0), C.expand_as(x))
    expected = (x + 1.2 * (0.25 * (mu - x) + 0.75 * delta)).clamp(min=0.0)
    assert torch.allclose(got, expected, atol=1e-5)
    # the buffers stay out of the checkpoint
    assert not any("closed_form" in k for k in mixed.state_dict())


def test_a_fall_reaches_the_mean_without_any_cell_below_zero():
    """beta 1, scale 1: the cells' mean is control + C wherever C >= -control, though most
    cells do not express the gene - a constant shift clipped at zero would fall short."""
    import torch

    from test_modulation import N_GENES

    _, mixed, _ = blended_pair(1.0, scale=1.0)
    P = mixed.n_perturbations
    x = sparse_cells()
    control = x.mean(dim=0)
    effects = torch.zeros(P, N_GENES)
    effects[2] = -0.6 * control * torch.linspace(0.2, 1.4, N_GENES)  # some falls exceed it
    effects[2, ::3] = 0.4                                             # and some rises
    mixed.attach_closed_form(effects, torch.ones(P, dtype=torch.bool), control)
    with torch.no_grad():
        cells = mixed.predict(x, [2])
    assert (cells >= 0).all()
    target = (control + effects[2]).clamp(min=0.0)
    assert torch.allclose(cells.mean(dim=0), target, atol=1e-4)
    clipped = (x + effects[2]).clamp(min=0.0).mean(dim=0)
    assert (clipped - target).abs().max() > 0.1  # what the constant shift would give


def test_a_condition_the_ridge_does_not_cover_is_the_model_alone():
    import torch

    from test_modulation import N_GENES, control_cells

    plain, mixed, _ = blended_pair(0.75, scale=1.2)
    P = mixed.n_perturbations
    known = torch.ones(P, dtype=torch.bool)
    known[3] = False
    mixed.attach_closed_form(torch.randn(P, N_GENES), known, torch.ones(N_GENES))
    x = control_cells()
    with torch.no_grad():
        assert torch.allclose(mixed.predict(x, [1, 3]), plain.predict(x, [1, 3]))
        assert not torch.allclose(mixed.predict(x, [1, 2]), plain.predict(x, [1, 2]))


def test_a_blend_without_a_ridge_is_refused():
    from test_modulation import control_cells

    _, mixed, _ = blended_pair(0.5)
    with pytest.raises(RuntimeError, match="no closed form is attached"):
        mixed.predict(control_cells(), [1])


def test_the_blend_has_its_own_export_folder_and_queue_lines():
    import ensemble_queue as eq
    from run_celleval import celleval_dir

    assert celleval_dir("sample", None, True, 128, None, "single", 1.2, "matched", 0.75) == \
        "celleval_sample_bounded_e1p2_cf0p75_m_n128_single"
    assert celleval_dir("soft", None, True, 128, None, None, None, "matched", 0.5, 0.3) == \
        "celleval_soft_bounded_cf0p5a0p3_m_n128"
    assert celleval_dir("soft", None, True, 128, None, None, None, "matched", 0.0) == \
        "celleval_soft_bounded_m_n128"
    job = eq.plan({"t3": "base"}, members=3)[0]
    text = "\n".join(eq.score_lines(job, 1, None, "matched", (0.75, None)))
    assert "--sources matched --closed-form 0.75" in text
    assert ".val_scored_all_soft_m_cf0p75" in text
    compare = "\n".join(eq.compare_lines({"t3": "base"}, {}, "matched", {"t3": (0.75, None)}))
    assert ("base:m='results/runs/cDfmP_s?' baseens:m='results/runs/cDfmPens_g*' "
            "baseens:m+cf0.75='results/runs/cDfmPens_g*'") in compare
