"""The co-expression perturbation encoder, model.coexpression_k (src/models/coexpression.py).

    python -m pytest tests/test_coexpression.py -v

c_a = c_bar + E k_a + M z_a + delta_a with z_a = MLP(sum_{j in N(t_a)} r_{t_a j} h_j).
What the design says cannot fail: off by default; r is the Pearson correlation, signed,
over the cells given and nothing else; a gene is never its own neighbour; centring on the
condition removes the between-condition part; with M = 0 the model is the model without
the encoder, exactly; a perturbation's own gene never enters its code; an unseen
perturbation is predicted through the encoder; the graph is cached and saved with the run.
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
from src.models import coexpression as cx  # noqa: E402
from src.models.model import PathwayModulation  # noqa: E402
from test_encoder import knowledge, train_like  # noqa: E402
from test_modulation import N_GENES, N_PERTURBATIONS, FakeObservables, control_cells  # noqa: E402

TARGETS = [3, 7, 11, 15, 19, 23]          # perturbation a targets gene TARGETS[a]
K = 5


def graph(seed: int = 0):
    cells = np.random.default_rng(seed).gamma(2.0, 0.5, (300, N_GENES)).astype(np.float32)
    return cx.top_neighbours(cx.coexpression_correlation(cells), K)


def encoder(layers: int = 1, seed: int = 0) -> cx.CoexpressionEncoder:
    index, weight = graph(seed)
    torch.manual_seed(5)
    return cx.CoexpressionEncoder(TARGETS, index, weight, dim=8, layers=layers)


def build(k=None, coexpression=None, *overrides: str) -> PathwayModulation:
    config = config_module.load(["model.response=generator", *overrides])
    torch.manual_seed(0)
    return PathwayModulation(config, FakeObservables(), N_PERTURBATIONS, knowledge=k,
                             coexpression=coexpression).eval()


def mean(model, perturbations):
    with torch.no_grad():
        return model(control_cells(), perturbations)["mean"]


# ------------------------------------------------------------------- default

def test_the_default_is_off():
    assert config_module.load([])["model"]["coexpression_k"] == 0
    names = {n for n, _ in build(knowledge()).named_parameters()}
    assert not any("coexpression" in n for n in names)


# --------------------------------------------------------------------- graph

def test_r_is_the_pearson_correlation_whatever_the_chunk():
    rng = np.random.default_rng(1)
    cells = rng.gamma(2.0, 0.5, (257, 12)).astype(np.float32) + 3.0   # a large mean
    cells[:, 4] = 0.5 * cells[:, 2] + rng.normal(0, 0.1, 257)
    r = cx.coexpression_correlation(cells).numpy()
    assert np.allclose(r, np.corrcoef(cells.T), atol=1e-5)
    assert np.allclose(cx.coexpression_correlation(cells, chunk=7).numpy(), r, atol=1e-5)


def test_a_gene_is_never_its_own_neighbour_and_the_sign_is_kept():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(400, 1))
    cells = rng.normal(size=(400, 8))
    cells[:, 1] = base[:, 0] + 0.05 * rng.normal(size=400)
    cells[:, 2] = -base[:, 0] + 0.05 * rng.normal(size=400)
    cells[:, 0] = base[:, 0]
    index, weight = cx.top_neighbours(cx.coexpression_correlation(cells), 2)
    assert set(index[0]) == {1, 2}
    assert weight[0][list(index[0]).index(1)] > 0.9
    assert weight[0][list(index[0]).index(2)] < -0.9
    assert all(g not in index[g] for g in range(8))


def test_centring_on_the_condition_removes_the_between_condition_part():
    rng = np.random.default_rng(3)
    cells = rng.normal(size=(600, 3))
    labels = np.repeat([0, 1], 300)
    cells[labels == 1, :2] += 5.0          # genes 0 and 1 rise together BETWEEN conditions
    plain = cx.coexpression_correlation(cells).numpy()
    within = cx.coexpression_correlation(cells, labels).numpy()
    assert plain[0, 1] > 0.8              # 6.25 / (6.25 + 1) = 0.86
    assert abs(within[0, 1]) < 0.1


def test_a_gene_that_never_varies_correlates_with_nothing():
    cells = np.random.default_rng(4).normal(size=(50, 4))
    cells[:, 3] = 2.0
    r = cx.coexpression_correlation(cells).numpy()
    assert np.isfinite(r).all()
    assert np.all(r[3] == 0.0) and np.all(r[:, 3] == 0.0)


# ---------------------------------------------------------------- the model

@pytest.mark.parametrize("perturbations", [[], [0], [1, 3], [0, 2, 5]])
def test_with_m_at_zero_the_model_is_the_model_without_the_encoder(perturbations):
    off = build(knowledge())
    train_like(off)
    on = build(knowledge(), encoder())
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected
    assert missing and all("coexpression" in key for key in missing)
    assert float(on.modulation.operators.coexpression_map.abs().max()) == 0.0
    assert torch.equal(mean(off, perturbations), mean(on, perturbations))


def test_without_knowledge_the_encoder_starts_from_the_lookup_table():
    """c = c_bar + M z + delta = 1 + 0 + 0: the table's starting point, c_a = 1."""
    table, coded = build(), build(None, encoder())
    for pert in range(N_PERTURBATIONS):
        with torch.no_grad():
            assert torch.equal(table.modulation.generator(pert),
                               coded.modulation.generator(pert))


def test_a_perturbation_s_own_gene_never_enters_its_code():
    code = encoder()
    with torch.no_grad():
        before = code(2).clone()
        code.embedding[TARGETS[2]] += 10.0
        assert torch.equal(code(2), before)
        neighbour = int(code.neighbour_index[TARGETS[2], 0])
        code.embedding[neighbour] += 10.0
        assert not torch.allclose(code(2), before)


def test_more_layers_reach_the_neighbours_neighbours():
    code = encoder(layers=2)
    first = set(code.neighbour_index[TARGETS[0]].tolist())
    second = {int(j) for i in first for j in code.neighbour_index[i]} - first - {TARGETS[0]}
    with torch.no_grad():
        before = code(0).clone()
        code.embedding[sorted(second)[0]] += 10.0
    assert not torch.allclose(code(0), before)


def test_an_unseen_perturbation_is_predicted_through_the_encoder():
    model = build(knowledge(), encoder())
    train_like(model)                      # moves M and the encoder too
    operators = model.modulation.operators
    operators.seen[2] = False
    with torch.no_grad():
        before = model.modulation.generator(2).clone()
        operators.coefficient[2].normal_(0.0, 5.0)        # private: not read
        assert torch.equal(model.modulation.generator(2), before)
        neighbour = int(operators.coexpression.neighbour_index[TARGETS[2], 0])
        operators.coexpression.embedding[neighbour] += 3.0
        assert not torch.allclose(model.modulation.generator(2), before)


def test_the_gradient_reaches_m_first_and_then_only_the_genes_a_combination_touches():
    model = build(knowledge(), encoder()).train()
    model.modulation.dropout = 0.0
    operators = model.modulation.operators
    with torch.no_grad():                  # zero readouts pass no gradient to any generator
        for layer in (model.modulation.to_u, model.modulation.to_v):
            layer.weight.normal_(0.0, 1.0)
    model(control_cells(), [1, 3])["mean"].sum().backward()
    assert float(operators.coexpression_map.grad.abs().sum()) > 0.0
    grad = operators.coexpression.embedding.grad
    assert grad is None or float(grad.abs().sum()) == 0.0         # M = 0 blocks it
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        operators.coexpression_map.normal_(0.0, 0.5)
    model(control_cells(), [1, 3])["mean"].sum().backward()
    grad = operators.coexpression.embedding.grad.abs().sum(dim=1)
    touched = {int(j) for t in (TARGETS[1], TARGETS[3])
               for j in operators.coexpression.neighbour_index[t]}
    assert all(float(grad[j]) > 0 for j in touched)
    assert all(float(grad[j]) == 0 for j in range(N_GENES) if j not in touched)


def test_the_graph_is_saved_with_the_model():
    state = build(knowledge(), encoder()).state_dict()
    for name in ("neighbour_index", "neighbour_weight", "target"):
        assert f"modulation.operators.coexpression.{name}" in state


def test_shared_modes_are_required():
    with pytest.raises(ValueError, match="shared modes"):
        build(None, encoder(), "model.shared_rank=0", "model.private_rank=4")


def test_the_encoder_must_cover_every_perturbation():
    index, weight = graph()
    short = cx.CoexpressionEncoder(TARGETS[:4], index, weight, dim=8)
    with pytest.raises(ValueError, match="perturbations"):
        build(None, short)


# ------------------------------------------------------------ build_encoder

def fake_data():
    rng = np.random.default_rng(6)
    x = rng.gamma(2.0, 0.5, (5 * 40, 10)).astype(np.float32)
    rows = {c: np.arange(i * 40, (i + 1) * 40)
            for i, c in enumerate(["ctrl", "A+ctrl", "B+ctrl", "A+B", "C+ctrl"])}
    return SimpleNamespace(x=x, rows=rows, perturbations=["A", "B", "C"],
                           gene_names=np.array(["A", "B", "C"] + [f"g{i}" for i in range(7)]))


def config_with(*overrides):
    return config_module.load(["model.response=generator", "model.coexpression_k=3",
                               "model.coexpression_dim=4", *overrides])


def test_build_encoder_reads_only_the_rows_it_is_given_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "CACHE_DIR", str(tmp_path))
    data = fake_data()
    train = ["A+ctrl", "B+ctrl", "A+B"]
    rows = np.concatenate([data.rows[c] for c in ["ctrl", *train]])
    first, summary = cx.build_encoder(config_with(), data, rows, data.x[rows], train, "cpu")
    assert first.target.tolist() == [0, 1, 2]
    assert os.path.exists(summary["graph"])
    # a held-out condition's cells changed: the graph is the same (rebuilt, not cached)
    data.x[data.rows["C+ctrl"]] = 100.0 * np.random.default_rng(7).random((40, 10))
    os.remove(summary["graph"])
    second, _ = cx.build_encoder(config_with(), data, rows, data.x[rows], train, "cpu")
    assert torch.equal(first.neighbour_index, second.neighbour_index)
    assert torch.equal(first.neighbour_weight, second.neighbour_weight)
    # and the same key is read back instead of recomputed
    monkeypatch.setattr(cx, "coexpression_correlation",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    third, _ = cx.build_encoder(config_with(), data, rows, data.x[rows], train, "cpu")
    assert torch.equal(first.neighbour_index, third.neighbour_index)


def test_build_encoder_centres_on_each_cell_s_condition(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "CACHE_DIR", str(tmp_path))
    data = fake_data()
    train = ["A+ctrl", "B+ctrl"]
    rows = np.concatenate([data.rows[c] for c in ["ctrl", *train]])
    seen = {}

    def spy(cells, labels=None, device="cpu", chunk=8192):
        seen["labels"] = labels
        return torch.eye(cells.shape[1])

    monkeypatch.setattr(cx, "coexpression_correlation", spy)
    cx.build_encoder(config_with("model.coexpression_centre=condition"), data, rows,
                     data.x[rows], train, "cpu")
    labels = seen["labels"]
    assert len(labels) == len(rows) and len(set(labels.tolist())) == 3
    assert len(set(labels[:40].tolist())) == 1          # the control rows share a label


def test_build_encoder_refuses_a_perturbation_that_is_not_a_gene(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "CACHE_DIR", str(tmp_path))
    data = fake_data()
    data.perturbations = ["A", "Panobinostat"]
    rows = data.rows["ctrl"]
    with pytest.raises(ValueError, match="not genes"):
        cx.build_encoder(config_with(), data, rows, data.x[rows], [], "cpu")


# ---------------------------------------------------------------- training

def test_training_moves_m_and_the_embeddings():
    import test_virtual as tv
    from src.train import loop

    config, data, stats = tv.world()
    rows = np.concatenate([data.rows[c] for c in [data.control_condition, *tv.TRAIN]])
    index, weight = cx.top_neighbours(cx.coexpression_correlation(data.x[rows]), K)
    torch.manual_seed(0)
    code = cx.CoexpressionEncoder(list(range(len(tv.PERTS))), index, weight, dim=8)
    start = code.embedding.detach().clone()
    model = PathwayModulation(config, FakeObservables(), len(tv.PERTS), coexpression=code)
    loop.train(model, data, stats, list(tv.TRAIN), config, "cpu",
               np.random.default_rng(0), lambda message: None)
    operators = model.modulation.operators
    assert float(operators.coexpression_map.abs().max()) > 0.0
    assert not torch.equal(operators.coexpression.embedding.detach(), start)
    assert all(torch.isfinite(p).all() for p in model.parameters())
