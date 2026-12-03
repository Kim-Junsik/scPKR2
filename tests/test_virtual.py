"""What the virtual-set term guarantees - src/train/virtual.py, train.virtual_weight.

    python -m pytest tests/test_virtual.py -v
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from src import config as config_module  # noqa: E402
from src.data.conventions import ConditionNaming  # noqa: E402
from src.models.model import PathwayModulation  # noqa: E402
from src.train import loop, virtual  # noqa: E402
from test_modulation import FakeObservables, N_GENES  # noqa: E402

PERTS = ["A", "B", "C", "D", "E", "F"]
TRAIN = ["A", "B", "C", "D", "A+B", "B+C", "C+D", "D+E", "E+A", "E+B"]
TEST = ["A+C"]
EXCLUDED = ["B+D", "E"]
READ: list[str] = []


class ReadMeans(dict):
    """Records every condition whose mean is read, so a leak is a list to assert on."""

    def __getitem__(self, key):
        READ.append(key)
        return super().__getitem__(key)


def world(train=tuple(TRAIN), seed=0):
    rng = np.random.default_rng(seed)
    config = config_module.load(["model.response=generator", "train.device=cpu",
                                 "train.epochs=2", "train.batch_size=16",
                                 "train.save_every=0"])
    naming = ConditionNaming.from_config(config)
    control = naming.control if hasattr(naming, "control") else "ctrl"
    conditions = [control, *train, *TEST, *EXCLUDED]
    effect = {p: rng.normal(0, 0.3, N_GENES) for p in PERTS}
    cells, rows = [], {}
    for condition in conditions:
        shift = sum((effect[g] for g in naming.genes(condition)), np.zeros(N_GENES))
        base = rng.gamma(2.0, 0.4, (32, N_GENES)) * (rng.random((32, N_GENES)) > 0.4)
        rows[condition] = np.arange(len(cells) * 32, (len(cells) + 1) * 32)
        cells.append(np.maximum(base + shift, 0.0))
    x = np.concatenate(cells).astype(np.float32)
    means = ReadMeans({c: x[r].mean(axis=0) for c, r in rows.items()})
    stats = SimpleNamespace(mean=means, control=x[rows[control]].mean(axis=0),
                            n={c: 32 for c in conditions}, has=lambda c: c in rows,
                            control_condition=control)
    data = SimpleNamespace(naming=naming, rows=rows, control_condition=control, x=x,
                           gene_names=np.array([f"g{i}" for i in range(N_GENES)]),
                           pert_index={p: i for i, p in enumerate(PERTS)},
                           cells=lambda c: x[rows[c]], n_genes=N_GENES)
    return config, data, stats


@pytest.fixture(autouse=True)
def one_fold(monkeypatch):
    fold = {"train": list(TRAIN), "test": list(TEST), "excluded": list(EXCLUDED),
            "held_out_singles": ["E"]}
    monkeypatch.setattr(virtual.splits, "folds", lambda config, method: [fold])
    READ.clear()


def sets(config, data, stats, train=TRAIN, kind=None):
    if kind is not None:
        config["train"]["virtual_target"] = kind
    return virtual.VirtualSets(data, stats, list(train), config, "cpu")


def test_the_default_is_off():
    defaults = config_module.load([])["train"]
    assert defaults["virtual_weight"] == 0.0
    # the runs trained before the additive target keep the meaning of their configs
    assert defaults["virtual_target"] == "ridge"


def test_the_pool_is_unmeasured_and_never_held_out():
    config, data, stats = world()
    built = sets(config, data, stats)
    pool = {frozenset(s) for s in built.singles + built.pairs}
    held = {frozenset(data.naming.genes(c)) for c in TRAIN + TEST + EXCLUDED}
    assert pool and not pool & held
    # F is in no training condition: there is no w_F, so no set may hold it.
    assert not any("F" in s for s in pool)
    # Every other pair of training perturbations is there.
    assert {frozenset(p) for p in (("A", "D"), ("C", "E"))} == pool


@pytest.mark.parametrize("kind", ["ridge", "additive"])
def test_only_training_means_are_read(kind):
    config, data, stats = world()
    READ.clear()
    built = sets(config, data, stats, kind=kind)
    for _ in range(20):
        built.draw()
    assert set(READ) <= set(TRAIN)


@pytest.mark.parametrize("kind", ["ridge", "additive"])
def test_held_out_cells_do_not_move_the_target(kind):
    config, data, stats = world()
    before = sets(config, data, stats, kind=kind).target(("A", "D"))
    for condition in TEST + EXCLUDED:
        dict.__setitem__(stats.mean, condition, stats.mean[condition] + 100.0)
    assert torch.equal(before, sets(config, data, stats, kind=kind).target(("A", "D")))


# ------------------------------------------- the additive target (train.virtual_target)

def test_the_additive_target_is_control_plus_the_measured_singles():
    config, data, stats = world()
    built = sets(config, data, stats, kind="additive")
    mean = lambda c: torch.as_tensor(dict.__getitem__(stats.mean, c), dtype=torch.float32)
    control = torch.as_tensor(stats.control, dtype=torch.float32)
    expected = (mean("A") + mean("D") - control).clamp_min(0.0)
    assert torch.allclose(built.target(("A", "D")), expected, atol=1e-6)
    # only the singles' means are read: no double enters the target
    READ.clear()
    sets(config, data, stats, kind="additive")
    assert set(READ) == {"A", "B", "C", "D"}


def test_the_additive_pool_is_pairs_whose_both_singles_were_measured():
    config, data, stats = world()
    built = sets(config, data, stats, kind="additive")
    # E occurs in training doubles but was never measured alone (it is held out), so C+E -
    # in the ridge pool - has no additive target; every measured single is a training
    # condition, so no single is left to draw.
    assert {frozenset(s) for s in built.pairs} == {frozenset(("A", "D"))}
    assert built.singles == [] and built.single_share == 0.0
    ridge_pool = sets(config, data, stats, kind="ridge")
    assert frozenset(("C", "E")) in {frozenset(s) for s in ridge_pool.pairs}


def test_the_additive_target_fits_nothing(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the additive target must not fit a ridge")

    monkeypatch.setattr(virtual, "ridge", refuse)
    monkeypatch.setattr(virtual, "leave_one_out", refuse)
    config, data, stats = world()
    built = sets(config, data, stats, kind="additive")
    assert built.alpha is None
    for _ in range(5):
        members, target = built.draw()
        assert len(members) == 2 and torch.isfinite(target).all()


def test_an_unknown_target_is_refused():
    config, data, stats = world()
    with pytest.raises(SystemExit, match="additive or ridge"):
        sets(config, data, stats, kind="lasso")


def test_leave_one_out_is_the_refit_it_stands_for():
    rng = np.random.default_rng(3)
    x = (rng.random((14, 5)) < 0.45).astype(float)
    x[np.arange(14), np.arange(14) % 5] = 1.0
    y = rng.normal(size=(14, 7))
    counts = x.sum(axis=0)
    for alpha, value in virtual.leave_one_out(x, y, (0.1, 1.0)).items():
        errors = []
        for i in range(14):
            if not (counts[x[i] > 0] >= 2).all():
                continue
            keep = np.arange(14) != i
            w = virtual.ridge(x[keep], y[keep], alpha)
            errors.append(float(((y[i] - x[i] @ w) ** 2).sum()))
        assert abs(value - np.mean(errors)) < 1e-9


def test_the_target_is_the_composition_and_never_negative():
    config, data, stats = world()
    built = sets(config, data, stats)
    total = built.control + built.weights[built.row["A"]] + built.weights[built.row["D"]]
    assert torch.allclose(built.target(("A", "D")), total.clamp_min(0.0))
    built.weights[built.row["A"]] -= 100.0
    assert float(built.target(("A", "D")).min()) == 0.0


def test_no_unmeasured_set_is_an_error():
    config, data, stats = world()
    with pytest.raises(SystemExit):
        sets(config, data, stats, ["A", "B", "A+B"])


def run(weight, kind="ridge"):
    config, data, stats = world()
    config["train"]["virtual_weight"] = weight
    config["train"]["virtual_target"] = kind
    torch.manual_seed(0)
    model = PathwayModulation(config, FakeObservables(), len(PERTS))
    torch.manual_seed(0)
    drawn = []

    class Recording(np.random.Generator):
        def choice(self, *args, **kwargs):
            out = super().choice(*args, **kwargs)
            drawn.append(np.asarray(out).copy())
            return out

    rng = Recording(np.random.PCG64(0))
    parts = loop.train(model, data, stats, list(TRAIN), config, "cpu", rng,
                       lambda message: None)
    return model, parts, drawn


@pytest.mark.parametrize("kind", ["ridge", "additive"])
def test_weight_zero_trains_as_before_and_one_adds_the_term(kind):
    off, parts_off, _ = run(0.0, kind)
    on, parts_on, _ = run(1.0, kind)
    assert "virtual" not in parts_off
    assert np.isfinite(parts_on["virtual"]) and parts_on["virtual"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(off.parameters(), on.parameters()))


def test_the_two_targets_train_different_models():
    ridge_run, _, _ = run(1.0, "ridge")
    additive_run, _, _ = run(1.0, "additive")
    assert any(not torch.equal(a, b)
               for a, b in zip(ridge_run.parameters(), additive_run.parameters()))


def test_switching_it_on_draws_the_same_cells():
    """The virtual sets have their own stream: control and target picks are unchanged."""
    _, _, off = run(0.0)
    _, _, on = run(1.0)
    cells_off = [d for d in off if d.size <= 32][:2]
    cells_on = [d for d in on if d.size <= 32][:2]
    assert cells_off and all(np.array_equal(a, b) for a, b in zip(cells_off, cells_on))
