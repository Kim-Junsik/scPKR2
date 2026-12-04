"""eval.cic: the changes-in-changes realisation of the sample gate (src/eval/cic.py).

    python -m pytest tests/test_cic.py -v
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

from src import config as config_module  # noqa: E402
from src.data.conventions import ConditionNaming  # noqa: E402
from src.eval import celleval  # noqa: E402
from src.eval.cic import changes_in_changes, coupled_prediction  # noqa: E402
from run_celleval import celleval_dir  # noqa: E402


def cells(seed=0, n=300, genes=40, detection=0.5):
    rng = np.random.default_rng(seed)
    values = rng.gamma(1.5, 0.6, (n, genes)) * (rng.random((n, genes)) < detection)
    return values.astype(np.float32)


def test_where_the_two_draws_agree_every_cell_comes_back_unchanged():
    source, draw = cells(0), cells(1, n=800)
    out = changes_in_changes(source, draw, draw.copy(), np.random.default_rng(0))
    assert np.allclose(out, source, rtol=1e-6, atol=0)
    assert np.array_equal(out == 0, source == 0)


def test_the_null_draw_need_not_look_like_the_measured_cells():
    # A head that draws twice as many non-zeros, at ten times the size, still returns the
    # measured cells when the condition changes nothing: its defect is in both draws.
    source = cells(0)
    draw = cells(1, n=800, detection=0.9) * 10.0
    out = changes_in_changes(source, draw, draw.copy(), np.random.default_rng(0))
    assert np.allclose(out, source, rtol=1e-6, atol=0)


def test_a_scaled_draw_scales_the_expressed_values_and_keeps_the_zeros():
    # The draw reaches past every measured value: above the largest draw nothing is
    # scaled beyond max(x, the largest condition draw), the cap tested below.
    source, draw = cells(0), cells(1, n=800) * 3.0
    out = changes_in_changes(source, draw, 2.0 * draw, np.random.default_rng(0))
    assert np.allclose(out, 2.0 * source, rtol=1e-6, atol=0)


def test_a_fall_in_detection_turns_off_the_lowest_values_only():
    source, draw = cells(0, n=2000, genes=5), cells(1, n=4000, genes=5)
    off = draw.copy()
    lowest = draw <= np.quantile(np.where(draw > 0, draw, np.inf), 0.3, axis=0)
    off[lowest & (draw > 0)] = 0.0
    out = changes_in_changes(source, draw, off, np.random.default_rng(0))
    added = (out == 0).mean(axis=0) - (source == 0).mean(axis=0)
    expected = (off == 0).mean(axis=0) - (draw == 0).mean(axis=0)
    assert np.allclose(added, expected, atol=0.03)
    for g in range(source.shape[1]):
        turned_off = (source[:, g] > 0) & (out[:, g] == 0)
        kept = (source[:, g] > 0) & (out[:, g] > 0)
        assert source[turned_off, g].max() <= source[kept, g].min() + 1e-6


def test_a_rise_in_detection_turns_zeros_on():
    source, draw = cells(0, n=2000, genes=5), cells(1, n=4000, genes=5)
    on = draw.copy()
    rng = np.random.default_rng(3)
    zeros = draw == 0
    on[zeros & (rng.random(draw.shape) < 0.4)] = 1e-4   # below every expressed draw
    out = changes_in_changes(source, draw, on, np.random.default_rng(0))
    added = (source == 0).mean(axis=0) - (out == 0).mean(axis=0)
    expected = (draw == 0).mean(axis=0) - (on == 0).mean(axis=0)
    assert np.allclose(added, expected, atol=0.03)
    # what was expressed stays as it was
    assert np.allclose(out[source > 0], source[source > 0], rtol=1e-6)


def test_no_value_goes_above_the_cell_and_the_largest_condition_draw():
    source, draw = cells(0), cells(1, n=800)
    tiny = draw.copy()
    tiny[tiny > 0] = 1e-4                      # a null draw far below the measured values
    big = draw * 5.0
    out = changes_in_changes(source, tiny, big, np.random.default_rng(0))
    assert (out <= np.maximum(source, big.max(axis=0)) + 1e-6).all()


def test_shapes_and_signs_are_checked():
    source, draw = cells(0), cells(1, n=800)
    with pytest.raises(ValueError):
        changes_in_changes(source, draw, draw[:-1], np.random.default_rng(0))
    with pytest.raises(ValueError):
        changes_in_changes(source, -draw, draw, np.random.default_rng(0))


class Drawer:
    """A sample-gate model: each cell drawn afresh; a perturbation triples gene 0."""

    residual_coefficient = None
    residual_scale = 1.0

    def __init__(self, gate="sample"):
        self.head = SimpleNamespace(gate_mode=gate)

    def predict_scaled(self, x, perturbations, scale):
        return self.predict(x, perturbations)

    def eval(self):
        return self

    def predict(self, x, perturbations):
        g = x.shape[1]
        value = torch.bernoulli(torch.full_like(x, 0.5)) * torch.rand_like(x) * 20.0
        if perturbations:
            factor = torch.ones(g, dtype=x.dtype)
            factor[0] = 3.0
            value = value * factor
        return value


def test_the_model_path_applies_only_the_models_change():
    source = cells(0, n=128, genes=6)
    out = coupled_prediction(Drawer(), source, [0], "cpu", 4, np.random.default_rng(0))
    # common random numbers: the two draws differ by the factor alone, so it is exact
    assert np.allclose(out[:, 0], 3.0 * source[:, 0], rtol=1e-5)
    assert np.allclose(out[:, 1:], source[:, 1:], rtol=1e-6)


def test_the_model_path_leaves_the_global_generator_where_it_was():
    torch.manual_seed(11)
    expected = torch.rand(5)
    torch.manual_seed(11)
    coupled_prediction(Drawer(), cells(0, n=32, genes=4), [0], "cpu", 3,
                       np.random.default_rng(0))
    assert torch.equal(torch.rand(5), expected)


def test_the_model_path_refuses_the_soft_gate():
    with pytest.raises(ValueError):
        coupled_prediction(Drawer("soft"), cells(0, n=8, genes=3), [0], "cpu", 2,
                           np.random.default_rng(0))


def test_the_default_is_off_and_the_folder_name_says_when_it_is_on():
    assert config_module.load([])["eval"]["cic"] is False
    assert celleval_dir("sample", None, True, 128, None, "single", 1.2, "matched") == \
        "celleval_sample_bounded_e1p2_m_n128_single"
    assert celleval_dir("sample", None, True, 128, None, "single", 1.2, "matched",
                        None, None, True) == \
        "celleval_sample_bounded_e1p2_cic_m_n128_single"


def export_world(cic):
    cfg = config_module.load(["train.device=cpu", "eval.source_cells=matched"]
                             + (["eval.cic=true", "eval.cic_draws=3"] if cic else []))
    naming = ConditionNaming.from_config(cfg)
    ctrl = naming.control if hasattr(naming, "control") else "ctrl"
    control = cells(0, n=200, genes=6)
    real = {"A+B": cells(1, n=40, genes=6) + 1.0, "C+D": cells(2, n=50, genes=6) + 2.0}
    x = np.concatenate([control, real["A+B"], real["C+D"]])
    rows = {ctrl: np.arange(200), "A+B": np.arange(200, 240), "C+D": np.arange(240, 290)}
    data = SimpleNamespace(naming=naming, control_condition=ctrl, rows=rows,
                           cells=lambda c: x[rows[c]], pert_index={g: 0 for g in "ABCD"},
                           gene_names=np.array([f"g{i}" for i in range(6)]))
    return cfg, data, {"test": ["A+B", "C+D"]}, control


def test_the_export_realises_through_cic_and_the_real_side_is_unchanged():
    pairs = {}
    for cic in (False, True):
        cfg, data, fold, control = export_world(cic)
        pairs[cic] = celleval.build_pair(Drawer(), data, fold, cfg,
                                         np.random.default_rng(0), max_cells=30,
                                         pred_cells=16)
    assert np.array_equal(pairs[False][1].X, pairs[True][1].X)
    pred = pairs[True][0]
    block = pred.X[(pred.obs[celleval.PERT_COL] == "A+B").to_numpy()]
    assert block.shape == (16, 6)
    # matched sources, and the Drawer changes gene 0 only
    control_block = pred.X[(pred.obs[celleval.PERT_COL] == celleval.CONTROL_LABEL).to_numpy()]
    assert np.isin(block[:, 1:], control_block[:, 1:]).all()


# ------------------------------------------------------------------ the scripts around it

import arm_table  # noqa: E402
import ensemble_queue as eq  # noqa: E402
import val_queue as vq  # noqa: E402


def test_arm_table_reads_de_from_the_cic_export_only_when_asked():
    assert arm_table.strip_cic("baseens:1.2m+cic") == ("baseens:1.2m", True)
    assert arm_table.strip_cic("baseens:1.2m") == ("baseens:1.2m", False)
    assert arm_table.reading(arm_table.strip_cic("base:+cic")[0]) == \
        (None, "random", None, None)


def test_the_ensemble_queue_adds_the_cic_reading_beside_the_two_gates():
    job = {"tag": "nEp0fmens_comb_f0", "table": "t2", "members": []}
    plain = "\n".join(eq.score_lines(job, 0, 1.2, "matched"))
    coupled = "\n".join(eq.score_lines(job, 0, 1.2, "matched", None, True))
    assert "--cic" not in plain
    for block in ("single", "double"):
        assert f".val_scored_{block}_sample_e1p2_m_cic" in coupled
        assert f".val_scored_{block}_sample_e1p2_m\"" in coupled
        assert f".val_scored_{block}_soft_e1p2_m\"" in coupled
    assert coupled.count("--cic") == 2
    compare = "\n".join(eq.compare_lines({"t2": "base"}, {"t2": 1.2}, "matched", None, True))
    assert "baseens:1.2m+cic=" in compare


def test_the_validation_queue_adds_the_cic_reading_and_its_row():
    jobs = [{"tag": "v0_base_t2v_s0", "family": "t2v", "arm": "base", "table": "t2",
             "blocks": ["single", "double"], "overrides": [], "effect": 1.2,
             "pred_cells": 128, "sources": "matched", "cic": True, "data": [],
             "cache": "assets/val_t2v.h5ad"}]
    lines = "\n".join(vq.queue_lines(jobs, 0, "a", False, {"assets/val_t2v.h5ad": []}))
    assert lines.count("--cic") == 2
    assert ".val_scored_single_sample_e1p2_m_cic" in lines
    compare = "\n".join(vq.compare_lines("v0", jobs))
    assert "base:1.2m+cic='results/runs/v0_base_t2v_s*'" in compare


def test_de_rank_reads_the_cic_export_when_asked(tmp_path, monkeypatch, capsys):
    import de_rank
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(sys, "argv", ["de_rank.py", str(run), "--group", "single",
                                      "--group-export", "--gate", "sample", "--bound-mean",
                                      "--pred-cells", "128", "--results-tag", "ce0542",
                                      "--effect-scale", "1.2", "--sources", "matched",
                                      "--cic", "--no-table"])
    try:
        de_rank.main()
    except SystemExit:
        pass
    assert "celleval_sample_bounded_e1p2_cic_m_n128_single" in capsys.readouterr().out
