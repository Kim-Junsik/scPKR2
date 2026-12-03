"""What scripts/delta_scale.py --ensemble guarantees: seeds are grouped by fold, an ensemble of
identical seeds is that seed, the averaged prediction is the mean of the members, and MAE and
Pearson delta are the per-condition quantities cell-eval reports.

    python -m pytest tests/test_delta_scale.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import delta_scale as ds  # noqa: E402


def export(run: str, seed: int, n_cond: int = 4, n_genes: int = 6) -> dict:
    rng = np.random.default_rng(seed)
    names = [f"G{i}+G{i + 1}" for i in range(n_cond)]
    c = rng.random(n_genes) + 0.5
    return {"names": names, "labels": names, "genes": np.array([f"g{j}" for j in range(n_genes)]),
            "c_pred": c, "c_real": c.copy(),
            "Mp": c + rng.normal(0, 0.3, (n_cond, n_genes)),
            "Mr": c + rng.normal(0, 0.3, (n_cond, n_genes)), "run": run}


def test_fold_of_strips_only_the_seed():
    assert ds.fold_of("nEp0fm_f3_s1") == "nEp0fm_f3"
    assert ds.fold_of("nEp0fmV_comb_f0_s12") == "nEp0fmV_comb_f0"
    assert ds.fold_of("cDfmP_s4") == "cDfmP"


def test_identical_seeds_make_the_same_prediction():
    d = export("nEp0fm_f0_s0", 1)
    twin = {**d, "run": "nEp0fm_f0_s1"}
    (merged, scored), = ds.ensemble([(d, 0.9), (twin, 0.9)])
    assert np.isnan(scored)
    for k in ("mse", "mae", "pd", "l2", "DS"):
        assert ds.evaluate(merged)[k] == pytest.approx(ds.evaluate(d)[k])


def test_members_are_averaged_within_a_fold_only():
    runs = [(export(f"nEp0fm_f{f}_s{s}", 10 * f + s), float("nan")) for f in (0, 1) for s in (0, 1, 2)]
    out = ds.ensemble(runs)
    assert [d["run"] for d, _ in out] == ["nEp0fm_f0 (3 seeds)", "nEp0fm_f1 (3 seeds)"]
    f0 = [d for d, _ in runs if d["run"].startswith("nEp0fm_f0")]
    np.testing.assert_allclose(out[0][0]["Mp"], np.mean([d["Mp"] for d in f0], axis=0))


def test_disagreeing_seeds_are_refused():
    a, b = export("x_f0_s0", 1), export("x_f0_s1", 2)
    b["names"] = list(reversed(b["names"]))
    with pytest.raises(SystemExit):
        ds.ensemble([(a, 0.0), (b, 0.0)])


def test_mae_and_pearson_delta():
    d = export("x_f0_s0", 3)
    out = ds.evaluate(d)
    P, D = d["Mp"] - d["c_pred"], d["Mr"] - d["c_real"]
    assert out["mae"] == pytest.approx(np.mean(np.abs(d["Mp"] - d["Mr"]), axis=1).mean())
    assert out["pd"] == pytest.approx(np.mean([np.corrcoef(p, q)[0, 1] for p, q in zip(P, D)]))


def test_ours_table_prints_each_fold_without_scdfm(capsys):
    runs = [(export(f"nEp0fm_comb_f{f}_s{s}", 10 * f + s), float("nan"))
            for f in (0, 1) for s in (0, 1)]
    ds.ours_table("t2", "single", runs, "base")
    out = capsys.readouterr().out
    assert "nEp0fm_comb_f0 (2 seeds, mean)" in out and "nEp0fm_comb_f1 (2 seeds, mean)" in out
    assert out.count("fold mean: MSE") == 2
    for name in runs[0][0]["names"]:
        assert name in out
