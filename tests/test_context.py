"""The gene-level condition transformer (model.context_dim, src/models/context.py) and the
effect-size loss (train.size_weight, src/train/loop.py).

    python -m pytest tests/test_context.py -v

u <- u + r_S, r_S = w^T LN(Transformer(e_g + W [u_bar_g, s_bar_g, target_g, combination])).
What the design says cannot fail: off by default; with w = 0 the model is the model
without it, exactly; the control is never corrected, and under scope=combinations nor is a
single; r_S is one vector per condition whatever the cells; the module is told which genes
S perturbs; its reference point and target map are saved with the run; the gene
embeddings start from the training cells' co-expression axes and nothing else.

size = (log ||mu_hat - m_ctrl|| - log ||m_S - m_ctrl||)^2 over the genes S does not
perturb: zero at the right norm, the same for a factor too small as too large.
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
from src.models import context as cm  # noqa: E402
from src.models.model import PathwayModulation  # noqa: E402
from test_encoder import knowledge, train_like  # noqa: E402
from test_modulation import N_GENES, N_PERTURBATIONS, FakeObservables, control_cells  # noqa: E402

TARGETS = [3, 7, 11, 15, 19, -1]          # the last perturbation is not a modelled gene
COORDS = FakeObservables().dim


def context(scope: str = "all", seed: int = 0) -> cm.GeneContext:
    torch.manual_seed(seed)
    module = cm.GeneContext(N_GENES, COORDS, TARGETS, dim=8, layers=2, heads=2, scope=scope)
    with torch.no_grad():
        module.reference.normal_(0.0, 1.0)
    return module


def build(k=None, ctx=None, *overrides: str) -> PathwayModulation:
    config = config_module.load(["model.response=generator", *overrides])
    torch.manual_seed(0)
    return PathwayModulation(config, FakeObservables(), N_PERTURBATIONS, knowledge=k,
                             context=ctx).eval()


def pair(scope: str = "all", w: float = 0.0):
    """(without, with): the same trained-like weights, the second with the module."""
    off = build(knowledge())
    train_like(off)
    on = build(knowledge(), context(scope))
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected
    assert missing and all("context" in key for key in missing)
    if w:
        with torch.no_grad():
            on.modulation.context.out.weight.normal_(0.0, w)
    return off, on


def output(model, perturbations, cells=None):
    with torch.no_grad():
        return model(control_cells() if cells is None else cells, perturbations)


# ------------------------------------------------------------------- default

def test_both_are_off_by_default():
    defaults = config_module.load([])
    assert defaults["model"]["context_dim"] == 0
    assert defaults["train"]["size_weight"] == 0.0
    names = {n for n, _ in build(knowledge()).named_parameters()}
    assert not any("context" in n for n in names)


# ---------------------------------------------------------------- the model

@pytest.mark.parametrize("perturbations", [[], [0], [1, 3], [0, 2, 5]])
def test_with_w_at_zero_the_model_is_the_model_without_it(perturbations):
    off, on = pair()
    assert float(on.modulation.context.out.weight.abs().max()) == 0.0
    assert torch.equal(output(off, perturbations)["mean"], output(on, perturbations)["mean"])


def test_the_control_is_never_corrected():
    off, on = pair(w=1.0)
    assert torch.equal(output(off, [])["mean"], output(on, [])["mean"])
    assert float(on.modulation.context_shift([]).abs().max()) == 0.0


def test_a_single_is_never_corrected_under_scope_combinations():
    off, on = pair("combinations", w=1.0)
    for single in range(N_PERTURBATIONS):
        assert torch.equal(output(off, [single])["mean"], output(on, [single])["mean"])
    assert not torch.allclose(output(off, [1, 3])["mean"], output(on, [1, 3])["mean"])
    _, every = pair("all", w=1.0)
    assert not torch.allclose(output(off, [1])["mean"], output(every, [1])["mean"])


def test_r_is_one_vector_per_condition_whatever_the_cells():
    off, on = pair(w=0.05)
    shift = on.modulation.context_shift([1, 3])
    assert float(shift.abs().max()) > 0.0
    bound = on.modulation.log_factor_max - 0.5         # u is clamped at +-log_factor_max
    for seed in (1, 2):
        cells = control_cells(n=16 + seed, seed=seed)
        before, after = output(off, [1, 3], cells)["u"], output(on, [1, 3], cells)["u"]
        free = (before.abs() < bound) & (after.abs() < bound)
        assert int(free.sum()) > 50
        moved = (after - before)[free]
        assert torch.allclose(moved, shift.detach().expand_as(after)[free], atol=1e-5)


def test_the_inputs_mark_the_targets_and_the_combination():
    module = context()
    u_bar, s_bar = torch.randn(N_GENES), torch.randn(N_GENES)
    double = module.inputs(u_bar, s_bar, [1, 3])
    assert torch.equal(double[:, 0], u_bar) and torch.equal(double[:, 1], s_bar)
    assert set(torch.nonzero(double[:, 2]).flatten().tolist()) == {TARGETS[1], TARGETS[3]}
    assert bool((double[:, 3] == 1.0).all())
    single = module.inputs(u_bar, s_bar, [5])                 # not a modelled gene
    assert float(single[:, 2].abs().sum()) == 0.0 and float(single[:, 3].abs().sum()) == 0.0


def test_the_module_is_told_which_gene_was_perturbed():
    """Same predicted response, different target: a different correction."""
    module = context()
    with torch.no_grad():
        module.out.weight.normal_(0.0, 1.0)
        u_bar, s_bar = torch.randn(N_GENES), torch.randn(N_GENES)
        assert not torch.allclose(module(u_bar, s_bar, [0]), module(u_bar, s_bar, [1]))


def test_the_gradient_reaches_w_first_and_then_the_transformer_and_the_generators():
    _, on = pair()
    on.train()
    on.modulation.dropout = 0.0
    ctx = on.modulation.context
    on(control_cells(), [1, 3])["mean"].sum().backward()
    assert float(ctx.out.weight.grad.abs().sum()) > 0.0
    assert ctx.gene.grad is None or float(ctx.gene.grad.abs().sum()) == 0.0   # w = 0
    on.zero_grad(set_to_none=True)
    with torch.no_grad():
        ctx.out.weight.normal_(0.0, 0.5)
    on.modulation.context_shift([1, 3]).sum().backward()
    assert float(ctx.gene.grad.abs().sum()) > 0.0
    assert float(ctx.features.weight.grad.abs().sum()) > 0.0
    # through u_bar = W_u dp_bar: the correction also trains the generators it reads
    assert float(on.modulation.to_u.weight.grad.abs().sum()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0
               for p in on.modulation.operators.parameters())


def test_one_composition_serves_the_cells_and_the_reference():
    """Perturbation dropout draws once per compose(): cells and p_bar see one generator."""
    _, on = pair(w=0.05)
    on.train()
    on.modulation.dropout = 0.5
    calls = []
    compose = on.modulation.compose
    on.modulation.compose = lambda perts: calls.append(perts) or compose(perts)
    on(control_cells(), [1, 3])
    assert len(calls) == 1


def test_the_reference_and_the_target_map_are_saved_with_the_model():
    state = build(knowledge(), context()).state_dict()
    for name in ("reference", "target_column"):
        assert f"modulation.context.{name}" in state


def test_a_module_of_the_wrong_size_is_refused():
    with pytest.raises(ValueError, match="genes"):
        build(knowledge(), cm.GeneContext(N_GENES + 1, COORDS, TARGETS, dim=8, heads=2))
    with pytest.raises(ValueError, match="coordinates"):
        build(knowledge(), cm.GeneContext(N_GENES, COORDS + 1, TARGETS, dim=8, heads=2))
    with pytest.raises(ValueError, match="perturbations"):
        build(knowledge(), cm.GeneContext(N_GENES, COORDS, TARGETS[:4], dim=8, heads=2))
    with pytest.raises(ValueError, match="scope"):
        cm.GeneContext(N_GENES, COORDS, TARGETS, dim=8, heads=2, scope="pairs")
    with pytest.raises(ValueError, match="divisible"):
        cm.GeneContext(N_GENES, COORDS, TARGETS, dim=9, heads=2)


# ------------------------------------------------------------ the embeddings

def blocks(seed: int = 0, n: int = 500):
    rng = np.random.default_rng(seed)
    first, second = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    cells = np.concatenate([first + 0.3 * rng.normal(size=(n, 5)),
                            second + 0.3 * rng.normal(size=(n, 5))], axis=1)
    return cells.astype(np.float32)


def test_gene_axes_follow_the_coexpression_and_are_deterministic():
    axes = cm.gene_axes(blocks(), 4)
    assert tuple(axes.shape) == (10, 4)
    assert abs(float(axes.square().mean()) - 1.0) < 1e-5
    gram = axes @ axes.T
    within = [float(gram[i, j]) for i in range(5) for j in range(5) if i != j]
    across = [float(gram[i, j]) for i in range(5) for j in range(5, 10)]
    assert min(within) > 5 * max(abs(a) for a in across)
    assert torch.equal(axes, cm.gene_axes(blocks(), 4))


def test_gene_axes_pad_past_the_number_of_genes():
    axes = cm.gene_axes(blocks()[:, :3], 6)
    assert tuple(axes.shape) == (3, 6)
    assert float(axes[:, 3:].abs().max()) == 0.0


def fake_data():
    rng = np.random.default_rng(6)
    x = rng.gamma(2.0, 0.5, (120, 10)).astype(np.float32)
    return SimpleNamespace(x=x, control_rows=np.arange(40),
                           perturbations=["A", "B", "Drug"],
                           gene_names=np.array(["A", "B", "C"] + [f"g{i}" for i in range(7)]))


def config_with(*overrides):
    return config_module.load(["model.response=generator", "model.context_dim=4",
                               "model.context_heads=2", *overrides])


def test_build_context_maps_targets_sets_the_reference_and_reads_only_its_cells(monkeypatch):
    data = fake_data()
    seen = {}
    real = cm.gene_axes

    def spy(cells, dim, device="cpu"):
        seen["cells"] = np.asarray(cells).copy()
        return real(cells, dim, device)

    monkeypatch.setattr(cm, "gene_axes", spy)
    cells = data.x[:80]
    coordinates = torch.randn(40, 6)
    module, summary = cm.build_context(config_with(), data, cells, coordinates)
    assert module.target_column.tolist() == [0, 1, -1]
    assert torch.allclose(module.reference, coordinates.mean(dim=0))
    assert np.array_equal(seen["cells"], cells)
    assert summary["targets that are modelled genes"] == 2
    assert summary["init"] == "pca"
    seen.clear()
    random, _ = cm.build_context(config_with("model.context_init=random"), data, cells,
                                 coordinates)
    assert "cells" not in seen                            # no co-expression read
    assert not torch.equal(random.gene, module.gene)


def test_build_context_refuses_learned_coordinates():
    with pytest.raises(ValueError, match="latent_dim"):
        cm.build_context(config_with("model.latent_dim=4"), fake_data(),
                         fake_data().x[:80], torch.randn(40, 6))


# ---------------------------------------------------------------- size loss

def metric_world():
    import test_virtual as tv
    from src.train import loop

    config, data, stats = tv.world()
    conditions = [c for c in tv.TRAIN if stats.has(c)]
    means = loop.condition_means(data, stats, conditions, "cpu")
    return loop.MetricTargets(data, stats, means, 0.1, "cpu"), means


def test_the_size_term_is_zero_at_the_right_norm_and_symmetric_in_the_log():
    metric, means = metric_world()
    condition = "A+B"
    control = metric.control
    real = means[condition]
    assert float(metric.size(real, condition)) < 1e-10
    effect = real - control
    rotated = control + effect.roll(1)                    # same norm, other direction
    keep = metric.keep[condition]
    if torch.isclose(effect[keep].norm(), effect.roll(1)[keep].norm(), rtol=1e-4):
        assert float(metric.size(rotated, condition)) < 1e-6
    half = float(metric.size(control + 0.5 * effect, condition))
    double = float(metric.size(control + 2.0 * effect, condition))
    assert half > 0.0 and abs(half - double) < 1e-5
    assert abs(half - np.log(2.0) ** 2) < 1e-5


def test_the_size_term_pushes_a_short_effect_outward():
    metric, means = metric_world()
    condition = "A+B"
    scale = torch.tensor(0.5, requires_grad=True)
    predicted = metric.control + scale * (means[condition] - metric.control)
    metric.size(predicted, condition).backward()
    assert float(scale.grad) < 0.0                        # a step down the gradient grows it


def test_training_with_both_moves_the_readout_and_logs_the_size_term():
    import test_virtual as tv
    from src.train import loop

    config, data, stats = tv.world()
    config["train"]["size_weight"] = 1.0
    torch.manual_seed(0)
    module = cm.GeneContext(N_GENES, COORDS, [-1] * len(tv.PERTS), dim=8, layers=1, heads=2)
    model = PathwayModulation(config, FakeObservables(), len(tv.PERTS), context=module)
    parts = loop.train(model, data, stats, list(tv.TRAIN), config, "cpu",
                       np.random.default_rng(0), lambda message: None)
    assert "size" in parts and np.isfinite(parts["size"])
    assert float(model.modulation.context.out.weight.abs().max()) > 0.0
    assert all(torch.isfinite(p).all() for p in model.parameters())
