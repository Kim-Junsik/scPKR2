"""The drug encoder (model.drug_encoder) and the drug pair interaction
(model.drug_interaction), src/models/drugs.py.

    python -m pytest tests/test_drugs.py -v

c_a = c_bar + M_d MLP(f_a) + delta_a, and B_S += U diag(M_x sum_a h_a(S)) V with
h_a(S) = sum_b alpha_ab v_b - v_a. What the design says cannot fail: off by default; with
M_d and M_x at zero the model is the model without them, exactly; a single drug is never
changed by the interaction, nor is the control; the interaction does not depend on the
order of the drugs and adds nothing for two identical structures; the fingerprints are
saved with the run; similar structures start with similar embeddings; a perturbation
without a fingerprint is refused; perturbation dropout is live with the encoder.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from src import config as config_module  # noqa: E402
from src.models import drugs as dm  # noqa: E402
from src.models.model import PathwayModulation  # noqa: E402
from test_encoder import knowledge, train_like  # noqa: E402
from test_modulation import N_PERTURBATIONS, FakeObservables, control_cells  # noqa: E402

BITS = 64
INTERACTION = ["model.drug_interaction=true", "model.drug_interaction_dim=8"]


def fingerprints(seed: int = 0) -> np.ndarray:
    bits = (np.random.default_rng(seed).random((N_PERTURBATIONS, BITS)) < 0.2)
    return bits.astype(np.float32)


def encoder(seed: int = 0) -> dm.DrugEncoder:
    torch.manual_seed(100 + seed)
    return dm.DrugEncoder(fingerprints(seed), dim=8, hidden=16)


def build(k=None, drug=None, *overrides: str) -> PathwayModulation:
    config = config_module.load(["model.response=generator", *overrides])
    torch.manual_seed(0)
    return PathwayModulation(config, FakeObservables(), N_PERTURBATIONS, knowledge=k,
                             drug=drug).eval()


def pair(interaction: bool = True):
    """(without, with): the same trained-like weights, the second with the encoder (and
    the interaction) added at zero."""
    off = build(knowledge())
    train_like(off)
    on = build(knowledge(), encoder(), *(INTERACTION if interaction else []))
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected
    assert missing and all("drug" in key or "interaction" in key for key in missing)
    return off, on


def randomise(model, encoder_too: bool = True):
    with torch.no_grad():
        model.modulation.interaction.out.weight.normal_(0.0, 1.0)
        if encoder_too:
            model.modulation.operators.drug_map.normal_(0.0, 0.3)


def output(model, perturbations):
    with torch.no_grad():
        return model(control_cells(), perturbations)["mean"]


# ------------------------------------------------------------------- default

def test_both_are_off_by_default():
    defaults = config_module.load([])["model"]
    assert defaults["drug_encoder"] == "none"
    assert defaults["drug_interaction"] is False
    names = {n for n, _ in build(knowledge()).named_parameters()}
    assert not any("drug" in n or "interaction" in n for n in names)


# ---------------------------------------------------------------- the model

def test_at_the_start_the_encoder_is_the_lookup_table():
    """c_bar = 1, delta = 0, M_d = 0: every drug starts at c_a = 1, as the table does."""
    table, drug = build(), build(None, encoder())
    for pert in range(N_PERTURBATIONS):
        with torch.no_grad():
            assert torch.equal(table.modulation.generator(pert),
                               drug.modulation.generator(pert))


@pytest.mark.parametrize("perturbations", [[], [0], [1, 3], [0, 2, 5]])
def test_with_both_maps_at_zero_the_model_is_the_model_without_them(perturbations):
    off, on = pair()
    assert float(on.modulation.operators.drug_map.abs().max()) == 0.0
    assert float(on.modulation.interaction.out.weight.abs().max()) == 0.0
    assert torch.equal(output(off, perturbations), output(on, perturbations))


def test_a_single_and_the_control_are_never_changed_by_the_interaction():
    _, on = pair()
    randomise(on, encoder_too=False)
    response = on.modulation
    for single in range(N_PERTURBATIONS):
        assert float(response.interaction_generator([single]).abs().max()) == 0.0
    assert float(response.interaction_generator([]).abs().max()) == 0.0
    assert float(response.interaction_generator([1, 3]).abs().max()) > 0.0
    off, _ = pair()
    for single in range(N_PERTURBATIONS):
        assert torch.equal(output(off, [single]), output(on, [single]))
    assert not torch.allclose(output(off, [1, 3]), output(on, [1, 3]))


def test_the_interaction_ignores_order_and_is_zero_for_identical_structures():
    torch.manual_seed(0)
    module = dm.DrugInteraction(8, shared_rank=5, dim=4)
    with torch.no_grad():
        module.out.weight.normal_(0.0, 1.0)
    z = torch.randn(3, 8)
    for order in ([1, 0, 2], [2, 1, 0]):
        assert torch.allclose(module(z), module(z[order]), atol=1e-6)
    same = torch.randn(1, 8).expand(2, 8)
    assert float(module(same).abs().max()) == 0.0
    assert float(module(z[:1]).abs().max()) == 0.0


def test_the_composition_is_the_sum_plus_the_interaction():
    _, on = pair()
    randomise(on)
    response = on.modulation
    with torch.no_grad():
        expected = response.generator(1) + response.generator(3) + \
            response.interaction_generator([1, 3])
        assert torch.allclose(response.compose([3, 1]), expected, atol=1e-6)


def test_the_gradient_reaches_both_maps_first_and_then_the_networks():
    _, on = pair()
    on.train()
    on.modulation.dropout = 0.0
    response = on.modulation
    output_ = on(control_cells(), [1, 3])["mean"].sum()
    output_.backward()
    assert float(response.operators.drug_map.grad.abs().sum()) > 0.0
    assert float(response.interaction.out.weight.grad.abs().sum()) > 0.0
    net = response.operators.drug.net[0].weight
    assert net.grad is None or float(net.grad.abs().sum()) == 0.0       # both maps at 0
    on.zero_grad(set_to_none=True)
    randomise(on)
    on(control_cells(), [1, 3])["mean"].sum().backward()
    assert float(net.grad.abs().sum()) > 0.0
    assert float(response.interaction.query.weight.grad.abs().sum()) > 0.0


def test_dropout_is_live_with_the_encoder_and_not_without_one():
    on = build(None, encoder(), "model.perturbation_dropout=0.25")
    assert on.modulation.dropout == 0.25
    assert build(None, None, "model.perturbation_dropout=0.25").modulation.dropout == 0.0


def test_the_fingerprints_are_saved_with_the_model():
    _, on = pair()
    state = on.state_dict()
    key = "modulation.operators.drug.fingerprints"
    assert key in state
    assert torch.equal(state[key], torch.as_tensor(fingerprints()))


def test_what_cannot_be_built_is_refused():
    with pytest.raises(ValueError, match="needs model.drug_encoder"):
        build(knowledge(), None, *INTERACTION)
    with pytest.raises(ValueError, match="generator_dominance"):
        build(None, encoder(), *INTERACTION, "model.generator_dominance=true")
    small = dm.DrugEncoder(fingerprints()[:3], dim=8, hidden=16)
    with pytest.raises(ValueError, match="drugs"):
        build(None, small)
    config = config_module.load(["model.drug_encoder=morgan_r4_1024"])
    with pytest.raises(ValueError, match="generators"):
        PathwayModulation(config, FakeObservables(), N_PERTURBATIONS)


# ------------------------------------------------------------ the fingerprints

DRUGS = ["Alvespimycin", "Carmofur", "Cediranib", "Crizotinib", "Curcumin", "Dacinostat",
         "Danusertib", "Dasatinib", "Givinostat", "PCI-34051", "Panobinostat",
         "Pirarubicin", "SRT1720", "SRT2104", "SRT3025", "Sorafenib", "Tanespimycin"]


def assets_present() -> bool:
    return os.path.exists(os.path.join(ROOT, dm.DRUG_DIR, "fingerprints_morgan_r4_1024.npz"))


@pytest.mark.skipif(not assets_present(), reason="assets/drugs not present")
def test_fingerprints_follow_the_order_asked_and_refuse_genes(monkeypatch):
    monkeypatch.chdir(ROOT)
    order = ["Tanespimycin", "Alvespimycin", "Panobinostat"]
    bits = dm.load_fingerprints("morgan_r4_1024", order)
    every = dm.load_fingerprints("morgan_r4_1024", DRUGS)
    assert bits.shape == (3, 1024)
    assert np.array_equal(bits, every[[DRUGS.index(n) for n in order]])
    with pytest.raises(ValueError, match="no fingerprint"):
        dm.load_fingerprints("morgan_r4_1024", ["Panobinostat", "CEBPE"])
    with pytest.raises(ValueError, match="must be one of"):
        dm.load_fingerprints("none", DRUGS)


@pytest.mark.skipif(not assets_present(), reason="assets/drugs not present")
def test_the_summary_names_the_nearest_structure_and_similar_drugs_start_close(monkeypatch):
    monkeypatch.chdir(ROOT)
    config = config_module.load(["model.response=generator",
                                 "model.drug_encoder=morgan_r4_1024"])
    torch.manual_seed(0)
    module, summary = dm.build_drug_encoder(config, DRUGS)
    assert summary["nearest"]["Alvespimycin"] == "Tanespimycin 0.82"   # tanimoto csv
    assert summary["nearest"]["Dacinostat"] == "Panobinostat 0.34"
    assert summary["nearest"]["SRT1720"] == "SRT2104 0.43"
    with torch.no_grad():
        z = module.embed(list(range(len(DRUGS))))
    alv = DRUGS.index("Alvespimycin")
    distance = (z - z[alv]).norm(dim=1)
    distance[alv] = float("inf")
    assert int(distance.argmin()) == DRUGS.index("Tanespimycin")
    config["model"]["latent_dim"] = 4
    with pytest.raises(ValueError, match="latent_dim"):
        dm.build_drug_encoder(config, DRUGS)


# ------------------------------------------------------------------ training

def test_training_with_both_moves_the_maps_and_stays_finite():
    import test_virtual as tv
    from src.train import loop

    config, data, stats = tv.world()
    config["model"]["drug_interaction"] = True
    config["model"]["drug_interaction_dim"] = 8
    torch.manual_seed(0)
    bits = (np.random.default_rng(0).random((len(tv.PERTS), BITS)) < 0.2).astype(np.float32)
    module = dm.DrugEncoder(bits, dim=8, hidden=16)
    model = PathwayModulation(config, FakeObservables(), len(tv.PERTS), drug=module)
    loop.train(model, data, stats, list(tv.TRAIN), config, "cpu",
               np.random.default_rng(0), lambda message: None)
    response = model.modulation
    assert float(response.operators.drug_map.abs().max()) > 0.0
    assert float(response.interaction.out.weight.abs().max()) > 0.0
    assert all(torch.isfinite(p).all() for p in model.parameters())
