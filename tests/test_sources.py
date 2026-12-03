"""What eval.source_cells guarantees - src/eval/sources.py and the scripts that read it.

    python -m pytest tests/test_sources.py -v
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src import config as config_module  # noqa: E402
from src.data.conventions import ConditionNaming  # noqa: E402
from src.eval import celleval  # noqa: E402
from src.eval.sources import Sources, matched_order  # noqa: E402
from run_celleval import celleval_dir  # noqa: E402


def config(mode=None):
    overrides = ["train.device=cpu"] + ([f"eval.source_cells={mode}"] if mode else [])
    return config_module.load(overrides)


def control(seed=0, n=400, genes=60):
    rng = np.random.default_rng(seed)
    cells = rng.gamma(1.5, 0.6, (n, genes)) * (rng.random((n, genes)) > 0.5)
    return cells.astype(np.float32)


def test_the_default_is_the_random_draw_it_always_was():
    assert config_module.load([])["eval"]["source_cells"] == "random"
    cells = control()
    picked = Sources(cells, config(), np.random.default_rng(5))
    reference = np.random.default_rng(5)
    for n in (128, 50, 400, 700):
        expected = reference.choice(cells.shape[0], size=n, replace=cells.shape[0] < n)
        assert np.array_equal(picked.pick(n), expected)


def test_matched_consumes_no_random_numbers_and_is_deterministic():
    cells = control()
    rng = np.random.default_rng(1)
    first = Sources(cells, config("matched"), rng).pick(128)
    assert rng.bit_generator.state == np.random.default_rng(1).bit_generator.state
    assert np.array_equal(first, Sources(cells, config("matched"), rng).pick(128))
    assert len(set(first.tolist())) == 128


def test_every_prefix_is_the_shorter_order():
    cells = control()
    sources = Sources(cells, config("matched"), np.random.default_rng(0))
    long = sources.pick(200)
    assert np.array_equal(sources.pick(64), long[:64])
    assert np.array_equal(matched_order(cells, 64), long[:64])


def test_matched_cells_sit_closer_to_the_control_mean_than_random_draws():
    cells = control(seed=3)
    mean = cells.mean(axis=0)
    gap = lambda idx: float(np.linalg.norm(cells[idx].mean(axis=0) - mean))
    matched = gap(matched_order(cells, 64))
    rng = np.random.default_rng(0)
    draws = [gap(rng.choice(cells.shape[0], 64, replace=False)) for _ in range(200)]
    assert matched < min(draws)


def test_more_cells_than_the_control_holds_uses_every_cell_then_the_prefix():
    cells = control(n=50)
    picked = Sources(cells, config("matched"), np.random.default_rng(0)).pick(120)
    counts = np.bincount(picked, minlength=50)
    assert picked.size == 120 and counts.min() == 2 and counts.max() == 3
    assert np.array_equal(picked[100:], matched_order(cells, 20))


def test_an_unknown_mode_is_an_error():
    with pytest.raises(ValueError):
        Sources(control(), config("nearest"), np.random.default_rng(0))


def export_world(mode):
    cfg = config(mode)
    naming = ConditionNaming.from_config(cfg)
    ctrl_name = naming.control if hasattr(naming, "control") else "ctrl"
    cells = control(n=300, genes=20)
    real = {"A+B": cells[:40] + 1.0, "C+D": cells[40:90] + 2.0}
    x = np.concatenate([cells, real["A+B"], real["C+D"]])
    rows = {ctrl_name: np.arange(300), "A+B": np.arange(300, 340), "C+D": np.arange(340, 390)}
    data = SimpleNamespace(naming=naming, control_condition=ctrl_name, rows=rows,
                           cells=lambda c: x[rows[c]], pert_index={},
                           gene_names=np.array([f"g{i}" for i in range(20)]))
    fold = {"test": ["A+B", "C+D"]}
    return cfg, data, fold, cells


@pytest.mark.parametrize("mode", ["random", "matched"])
def test_the_export_transports_what_the_mode_says(mode):
    cfg, data, fold, cells = export_world(mode)
    pred, _ = celleval.build_pair(None, data, fold, cfg, np.random.default_rng(0),
                                  predictor=lambda c, condition: c, pred_cells=16)
    blocks = [pred.X[(pred.obs[celleval.PERT_COL] == label).to_numpy()]
              for label in ("A+B", "C+D")]
    if mode == "matched":
        assert np.array_equal(blocks[0], blocks[1])
        assert np.array_equal(blocks[0], cells[matched_order(cells, 16)])
    else:
        assert not np.array_equal(blocks[0], blocks[1])


def test_the_folder_name_changes_only_for_matched():
    assert celleval_dir("soft", None, True, 128, None, "double") == \
        "celleval_soft_bounded_n128_double"
    assert celleval_dir("soft", None, True, 128, None, "double", None, "random") == \
        "celleval_soft_bounded_n128_double"
    assert celleval_dir("sample", None, True, 128, None, None, 1.25, "matched") == \
        "celleval_sample_bounded_e1p25_m_n128"


def test_arm_table_reads_the_label():
    from arm_table import reading
    assert reading("V") == (None, "random", None, None)
    assert reading("V:1.25") == (1.25, "random", None, None)
    assert reading("V:m") == (None, "matched", None, None)
    assert reading("V:1.25m") == (1.25, "matched", None, None)
    assert reading("Vens:1.2m+cf0.75") == (1.2, "matched", 0.75, None)
    assert reading("Vens:m+cf0.5a0.3") == (None, "matched", 0.5, 0.3)


def test_the_queue_rescores_under_matched_into_its_own_marker():
    import val_queue
    jobs = val_queue.plan("v0", {"V": ["train.virtual_weight=1"]}, {}, ["t1"], [0], [(0, "a")])
    for job in jobs:
        job["effect"], job["pred_cells"], job["sources"] = None, 128, "matched"
    text = "\n".join(val_queue.queue_lines(jobs, 0, "a", False, {}))
    assert "--sources matched" in text and ".val_scored_double_soft_m" in text
    compare = "\n".join(val_queue.compare_lines("v0", jobs))
    assert "V:m='results/runs/v0_V_t1v_s*'" in compare
