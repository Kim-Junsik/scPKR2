"""The dominance gate, model.generator_dominance (src/models/generator.py).

    python -m pytest tests/test_dominance.py -v

B_S = sum_a w_a A_a with w_a = exp(-sum of the OTHER members' d_b), d_b = delta + m_b.
What the design says cannot fail: off by default; nested (zero parameters = the plain sum,
exactly); singles and the control never touched; order invariance kept; a dominant member
switches its partner off; delta makes every combination sub-additive; one number per
perturbation, never per pair; and training moves only what a training combination reaches.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from src import config as config_module  # noqa: E402
from src.models.generator import GeneratorResponse  # noqa: E402
from src.models.model import PathwayModulation  # noqa: E402
from test_generator import train_like  # noqa: E402
from test_modulation import FakeObservables, N_PERTURBATIONS, control_cells  # noqa: E402

LOW, HIGH = GeneratorResponse.DOMINANCE_RANGE


def build(gate: bool, extra: list[str] | None = None) -> PathwayModulation:
    config = config_module.load(["model.response=generator"]
                                + (["model.generator_dominance=true"] if gate else [])
                                + (extra or []))
    torch.manual_seed(0)
    model = PathwayModulation(config, FakeObservables(), N_PERTURBATIONS).eval()
    torch.manual_seed(1)
    train_like(model)
    return model


def set_gate(model, shared=0.0, each=None):
    response = model.modulation
    with torch.no_grad():
        response.dominance_shared.fill_(shared)
        response.dominance.zero_()
        for pert, value in (each or {}).items():
            response.dominance[pert] = value


def mean(model, perturbations):
    with torch.no_grad():
        return model(control_cells(), perturbations)["mean"]


def test_the_default_is_off_and_adds_no_parameter():
    assert config_module.load([])["model"]["generator_dominance"] is False
    off = build(False)
    assert off.modulation.dominance is None and off.modulation.dominance_shared is None
    names = {n for n, _ in off.named_parameters()}
    assert not any("dominance" in n for n in names)
    # so every checkpoint written before the gate loads unchanged
    fresh = build(False)
    fresh.load_state_dict(off.state_dict(), strict=True)


@pytest.mark.parametrize("perturbations", [[], [0], [2, 4], [0, 3, 5]])
def test_at_zero_the_gate_is_exactly_the_plain_sum(perturbations):
    off, on = build(False), build(True)
    assert torch.equal(mean(off, perturbations), mean(on, perturbations))


@pytest.mark.parametrize("perturbations", [[], [0], [3], [5]])
def test_singles_and_the_control_never_change_whatever_the_gate_learned(perturbations):
    off, on = build(False), build(True)
    set_gate(on, shared=1.3, each={0: 4.0, 3: -0.4, 5: 2.0})
    assert torch.equal(mean(off, perturbations), mean(on, perturbations))


def test_order_still_does_not_change_the_prediction():
    on = build(True)
    set_gate(on, shared=0.2, each={1: 3.0, 4: -0.3, 5: 1.0})
    assert torch.equal(mean(on, [1, 4, 5]), mean(on, [5, 1, 4]))


def test_a_dominant_member_switches_its_partner_off():
    on = build(True)
    set_gate(on, each={0: HIGH})
    response = on.modulation
    weights = response.composition_weights([0, 2])
    assert torch.allclose(weights, torch.tensor([1.0, math.exp(-HIGH)]))
    with torch.no_grad():
        composed = response.compose([2, 0])
        alone = response.compose([0])
    assert torch.allclose(composed, alone + math.exp(-HIGH) * response.compose([2]))
    # and the combination predicts what the dominant member does alone: its distance
    # from that is a small fraction of the plain sum's
    off = build(False)
    alone_mean = mean(on, [0])
    gated = float((mean(on, [0, 2]) - alone_mean).norm())
    summed = float((mean(off, [0, 2]) - alone_mean).norm())
    assert gated < 0.05 * summed


def test_the_shared_term_makes_every_combination_sub_additive():
    on = build(True)
    set_gate(on, shared=0.5)
    response = on.modulation
    assert torch.allclose(response.composition_weights([1, 4]),
                          torch.full((2,), math.exp(-0.5)))
    assert torch.allclose(response.composition_weights([0, 2, 5]),
                          torch.full((3,), math.exp(-1.0)))


def test_the_range_is_enforced():
    on = build(True)
    set_gate(on, each={1: 100.0, 2: -100.0})
    weights = on.modulation.composition_weights([1, 2])
    assert torch.allclose(weights, torch.tensor([math.exp(-LOW), math.exp(-HIGH)]))


def test_no_parameter_is_indexed_by_a_pair_of_perturbations():
    for name, parameter in build(True).named_parameters():
        assert N_PERTURBATIONS ** 2 not in tuple(parameter.shape), name


def test_the_gradient_reaches_the_gate_through_a_combination_only():
    on = build(True).train()
    response = on.modulation
    on(control_cells(), [3])["mean"].sum().backward()
    assert response.dominance.grad is None or float(response.dominance.grad.abs().sum()) == 0
    on.zero_grad(set_to_none=True)
    on(control_cells(), [1, 3])["mean"].sum().backward()
    grad = response.dominance.grad
    assert float(grad[1].abs()) > 0 and float(grad[3].abs()) > 0
    assert float(grad[[0, 2, 4, 5]].abs().sum()) == 0
    assert float(response.dominance_shared.grad.abs()) > 0


def test_the_explicit_interaction_is_formed_from_the_weighted_generators():
    on = build(True, ["model.generator_explicit_interaction=true"])
    set_gate(on, each={0: HIGH})
    with torch.no_grad():
        on.modulation.kappa.fill_(0.7)
        composed = on.modulation.compose([0, 2])
        alone = on.modulation.compose([0])
    # with the partner switched off, its anticommutator with 0 is switched off too
    assert float((composed - alone).abs().max()) < 0.01 * float(alone.abs().max())


def test_the_report_shows_the_weights():
    on = build(True)
    set_gate(on, shared=0.25)
    text = on.modulation.report([1, 2])
    assert "delta +0.250" in text and "w 0.78/0.78" in text


# --------------------------------------------------------------------- training

def test_training_moves_only_what_a_training_combination_reaches():
    import test_virtual as tv
    from src.train import loop

    config, data, stats = tv.world()
    config["model"]["generator_dominance"] = True
    torch.manual_seed(0)
    model = PathwayModulation(config, FakeObservables(), len(tv.PERTS))
    loop.train(model, data, stats, list(tv.TRAIN), config, "cpu",
               np.random.default_rng(0), lambda message: None)
    response = model.modulation
    in_a_pair = {tv.PERTS.index(g) for c in tv.TRAIN if "+" in c for g in c.split("+")}
    never = [i for i in range(len(tv.PERTS)) if i not in in_a_pair]
    assert never, "the world must hold a perturbation outside every training pair"
    assert all(float(response.dominance[i]) == 0.0 for i in never)
    assert all(float(response.dominance[i]) != 0.0 for i in in_a_pair)
    assert float(response.dominance_shared) != 0.0
    assert torch.isfinite(response.dominance).all()


# ------------------------------------------------------------------ scripts/dominance.py

def test_the_script_reads_the_weights_of_every_combination(monkeypatch, capsys):
    from types import SimpleNamespace

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import dominance
    from src.data.conventions import ConditionNaming

    model = build(True)
    set_gate(model, shared=0.1, each={0: HIGH})
    naming = ConditionNaming.from_config(config_module.load([]))
    data = SimpleNamespace(naming=naming,
                           pert_index={p: i for i, p in enumerate("ABCDEF")})
    fold = {"train": ["A", "A+C", "B+D"], "test": ["A+E", "C"]}
    monkeypatch.setattr(dominance, "load_run",
                        lambda run, device: ({}, data, None, fold, model))
    dominance.report("somewhere/v0_D_t3v0_s0", top=5)
    out = capsys.readouterr().out
    assert "delta +0.100" in out
    assert "A 0.90 / C 0.00" in out          # A switches C off (e^-6); C keeps delta
    assert "A 0.90 / E 0.00" in out          # and E, in a scored combination
    assert "B 0.90 / D 0.90" in out          # delta alone: exp(-0.1)
    assert out.index("trained on:") < out.index("B 0.90") < out.index("scored on:")


def test_the_script_says_so_when_the_gate_is_off(monkeypatch, capsys):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import dominance

    monkeypatch.setattr(dominance, "load_run",
                        lambda run, device: ({}, None, None, {}, build(False)))
    dominance.report("somewhere/base", top=5)
    assert "no dominance gate" in capsys.readouterr().out


def test_the_shared_term_can_be_held_at_zero():
    on = build(True, ["model.generator_dominance_shared=false"])
    names = {n for n, _ in on.named_parameters()}
    assert any(n.endswith("modulation.dominance") for n in names)
    assert not any("dominance_shared" in n for n in names)
    assert "dominance_shared" not in "".join(on.state_dict())
    response = on.modulation
    with torch.no_grad():
        response.dominance[0] = 2.0
    assert torch.allclose(response.composition_weights([0, 3]),
                          torch.tensor([1.0, math.exp(-2.0)]))
    assert torch.allclose(response.composition_weights([1, 3]), torch.ones(2))
    assert "delta +0.000" in response.report([1, 3])
