"""Seed ensembles of finished runs, scored through the same path as a single run.

An ensemble is a folder under results/runs holding only ensemble.json:

    {"members": ["nEp0fmV_f0_s0", "nEp0fmV_f0_s1", "nEp0fmV_f0_s2"]}

The members are sibling run folders: the same split and fold, different seeds. load_run
(src/eval/diagnostics.py) sees the manifest, loads every member with the same gate and
eval overrides, and returns an EnsembleModel. Everything downstream - the cell-eval
export, the N_p L2 of compute_l2, arm_table - then scores the ensemble exactly as it
scores one run, because every scoring path predicts through predict_cells.

THE PREDICTION. soft gate: the members' per-cell means averaged, so the ensemble mean is
the average of the members' means. sample gate: each cell is one member's sampled cell,
the member drawn uniformly per cell - a draw from the members' mixture, whose mean is
again the average mean. With eval.effect_scale s every member already returns
x + s (mu_k - x), so the averaged cell is x + s (mean_k mu_k - x) wherever no clip binds.
With eval.source_cells=matched every member transports the same control cells, so the
average is taken cell by cell over the same inputs.
"""

from __future__ import annotations

import json
import os

import torch
from torch import nn

MANIFEST = "ensemble.json"


def is_ensemble(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, MANIFEST))


def members_of(run_dir: str) -> list[str]:
    """The member run folders, resolved beside the ensemble folder."""
    with open(os.path.join(run_dir, MANIFEST), encoding="utf-8") as handle:
        names = json.load(handle)["members"]
    if len(names) < 2:
        raise ValueError(f"{run_dir}: an ensemble needs at least two members, got {names}")
    parent = os.path.dirname(os.path.abspath(run_dir))
    return [os.path.join(parent, name) for name in names]


def write_manifest(run_dir: str, members: list[str]) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, MANIFEST), "w", encoding="utf-8") as handle:
        json.dump({"members": [os.path.basename(m) for m in members]}, handle, indent=2)


class EnsembleModel(nn.Module):
    """The members' predictions combined; the interface predict_cells and the diagnostics use."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        if len(members) < 2:
            raise ValueError("an ensemble needs at least two members")
        self.members = nn.ModuleList(members)
        first = members[0]
        self.gate = first.head.gate_mode
        if self.gate not in ("soft", "sample"):
            raise ValueError(f"an ensemble realises the soft or sample gate, not {self.gate!r}")
        for m in members[1:]:
            if m.head.gate_mode != self.gate or m.n_genes != first.n_genes:
                raise ValueError("ensemble members disagree on the gate or the gene space")
        # predict_cells reads these; the calibration they belong to is inert in this model
        self.residual_coefficient = None
        self.residual_scale = 1.0

    # attributes the scoring scripts read from a single model, taken from the first member
    @property
    def n_genes(self) -> int:
        return self.members[0].n_genes

    @property
    def head(self):
        return self.members[0].head

    @property
    def modulation(self):
        return self.members[0].modulation

    @property
    def observables(self):
        return self.members[0].observables

    @property
    def effect_scale(self) -> float:
        return self.members[0].effect_scale

    @property
    def residual_scale_max(self) -> float:
        return self.members[0].residual_scale_max

    def predict(self, x: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        cells = torch.stack([m.predict(x, perturbations) for m in self.members])
        if self.gate == "soft":
            return cells.mean(dim=0)
        pick = torch.randint(len(self.members), (x.shape[0],), device=x.device)
        return cells[pick, torch.arange(x.shape[0], device=x.device)]

    def predict_scaled(self, x: torch.Tensor, perturbations: list[int],
                       scale: float) -> torch.Tensor:
        return self.predict(x, perturbations)

    # the diagnostics measure_transport reports beside L2; averaged over the members
    def residual(self, x: torch.Tensor, perturbations: list[int]) -> torch.Tensor:
        return torch.stack([m.residual(x, perturbations) for m in self.members]).mean(dim=0)

    def additive(self, perturbations: list[int]) -> torch.Tensor:
        return torch.stack([m.additive(perturbations) for m in self.members]).mean(dim=0)

    def observable_displacement(self, x: torch.Tensor,
                                perturbations: list[int]) -> torch.Tensor:
        return torch.stack([m.observable_displacement(x, perturbations)
                            for m in self.members]).mean(dim=0)

    def condition_scale(self, residual_mean: torch.Tensor) -> float:
        return self.residual_scale
