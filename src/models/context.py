"""A gene-level condition transformer: a per-gene correction to the log-gain u, read off a
condition's whole predicted response (model.context_dim).

    dp_bar = (exp(B_S) - I) p_bar             the generator's move of the CONTROL MEAN
    t_g    = e_g + W [u_bar_g, s_bar_g, target_g(S), combination(S)]
    h      = Transformer(t_1 .. t_G)          attention over the genes, one sequence per S
    r_S    = w^T LayerNorm(h_g)               [G], w = 0 at the start
    u     <- u + r_S                          mu = x exp(u + r_S) + softplus(v)

u_bar = W_u dp_bar and s_bar = softplus(v0 + W_v dp_bar) - softplus(v0) are what the
generator says S does to each gene of the average control cell; target_g is 1 on the genes
S perturbs; combination is 1 for a set of two or more.

WHY. Every gene's log-gain is a fixed linear readout of where the observables move, so the
generator path can say "the pathway moved" but not "this gene responds when THAT gene is
the target" or "these genes move together". The transformer reads the predicted response
of every gene at once, with the perturbed genes marked, and corrects each one. Its gene
embeddings start from the training cells' co-expression (their principal axes), which is
the structure scDFM's gene tokens carry; here the effect itself is still the generator's.

EXACT AT THE START. w = 0 and there is no bias, so r = 0 for any input and the model is the
model without this module. The control never reaches it, so "no perturbation changes
nothing" still holds.

ONE NUMBER PER GENE PER CONDITION, not per cell. The input is the response of p_bar, a
fixed point saved with the model, so r_S does not depend on which control cells a batch
drew or how scoring chunks them.

scope=combinations keeps r = 0 for a single (the module is not run): a single is its
generator alone, and r then describes only what a combination does beyond its members'
generators. A perturbation never measured alone - Table 2's held-out singles - is then
predicted by its generator only, not by a correction fitted to combinations.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

SCOPES = ("all", "combinations")
INITS = ("pca", "random")
FEATURES = 4


def gene_axes(cells, dim: int, device: str = "cpu") -> torch.Tensor:
    """[G, dim]: each gene's coordinates on the top principal axes of the gene-gene
    correlation over `cells`, scaled by sqrt(eigenvalue), so e_g . e_h approximates r_gh.
    Then scaled to unit RMS per entry. Axes past G (tiny gene sets) are zero.

    Deterministic: an exact eigendecomposition, the sign of each axis fixed by its
    largest entry. No random start, so the embedding a run begins from is a function of
    its training cells alone.
    """
    from .coexpression import coexpression_correlation

    r = coexpression_correlation(cells, device=device).to(device=device, dtype=torch.float64)
    values, vectors = torch.linalg.eigh(r)                       # ascending
    keep = min(dim, r.shape[0])
    values = values.flip(0)[:keep].clamp(min=0.0)
    vectors = vectors.flip(1)[:, :keep]
    sign = torch.sign(vectors.gather(0, vectors.abs().argmax(dim=0, keepdim=True)))
    vectors = vectors * torch.where(sign == 0, torch.ones_like(sign), sign)
    axes = torch.zeros(r.shape[0], dim, dtype=torch.float64, device=device)
    axes[:, :keep] = vectors * values.sqrt()
    rms = axes.square().mean().sqrt()
    if float(rms) > 0:
        axes = axes / rms
    return axes.float().cpu()


class GeneContext(nn.Module):
    """r_S, [G]: the transformer's correction to u for a perturbation set S."""

    def __init__(self, n_genes: int, coordinate_dim: int, target_column,
                 dim: int = 64, layers: int = 2, heads: int = 4, scope: str = "all",
                 gene_init: torch.Tensor | None = None):
        super().__init__()
        if scope not in SCOPES:
            raise ValueError(f"model.context_scope={scope!r}, expected one of {SCOPES}")
        if dim % heads:
            raise ValueError(f"model.context_dim={dim} is not divisible by "
                             f"model.context_heads={heads}")
        if layers < 1:
            raise ValueError("model.context_layers must be at least 1")
        self.n_genes = int(n_genes)
        self.dim = int(dim)
        self.scope = scope
        # PERSISTENT, both: a scored run uses the point and the target map it trained
        # with, not ones rebuilt and hoped to match.
        self.register_buffer("reference", torch.zeros(int(coordinate_dim)))
        self.register_buffer("target_column",
                             torch.as_tensor(np.asarray(target_column), dtype=torch.long))
        start = (torch.randn(self.n_genes, self.dim) if gene_init is None
                 else torch.as_tensor(gene_init, dtype=torch.float32))
        if tuple(start.shape) != (self.n_genes, self.dim):
            raise ValueError(f"gene_init is {tuple(start.shape)}, expected "
                             f"{(self.n_genes, self.dim)}")
        self.gene = nn.Parameter(start.clone())
        self.features = nn.Linear(FEATURES, self.dim)
        layer = nn.TransformerEncoderLayer(self.dim, int(heads), dim_feedforward=2 * self.dim,
                                           dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, int(layers),
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(self.dim)
        self.out = nn.Linear(self.dim, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    @property
    def n_perturbations(self) -> int:
        return int(self.target_column.shape[0])

    def active(self, perturbations: list[int]) -> bool:
        """Whether S is corrected at all: never the control, and under
        scope=combinations never a single."""
        if not perturbations:
            return False
        return self.scope == "all" or len(set(perturbations)) > 1

    def inputs(self, u_bar: torch.Tensor, s_bar: torch.Tensor,
               perturbations: list[int]) -> torch.Tensor:
        """[G, 4]: u_bar, s_bar, the target flag and the combination flag per gene."""
        target = torch.zeros(self.n_genes, device=u_bar.device, dtype=u_bar.dtype)
        index = torch.as_tensor(sorted(set(perturbations)), dtype=torch.long,
                                device=self.target_column.device)
        columns = self.target_column[index]
        columns = columns[columns >= 0]
        if columns.numel():
            target[columns.to(u_bar.device)] = 1.0
        combination = torch.full_like(target, float(len(set(perturbations)) > 1))
        return torch.stack([u_bar, s_bar, target, combination], dim=-1)

    def forward(self, u_bar: torch.Tensor, s_bar: torch.Tensor,
                perturbations: list[int]) -> torch.Tensor:
        """r_S, [G]. Exactly zero when S is not active."""
        if not self.active(perturbations):
            return torch.zeros_like(u_bar)
        tokens = self.gene + self.features(self.inputs(u_bar, s_bar, perturbations))
        hidden = self.encoder(tokens.unsqueeze(0)).squeeze(0)
        return self.out(self.norm(hidden)).squeeze(-1)

    def extra_repr(self) -> str:
        return (f"genes={self.n_genes}, dim={self.dim}, scope={self.scope}, "
                f"perturbations={self.n_perturbations}")


def build_context(config: dict, data, cells, control_coordinates: torch.Tensor,
                  device: str = "cpu"):
    """(GeneContext, summary) for model.context_dim > 0.

    `cells` are the training rows (control and training conditions), the leak surface
    every other fit in build_model uses; `control_coordinates` are the coordinates of the
    control cells among them, whose mean is the fixed point p_bar.
    """
    cfg = config["model"]
    dim = int(cfg["context_dim"])
    if int(cfg.get("latent_dim", 0)):
        raise ValueError("model.context_dim reads the response of a fixed point p_bar; "
                         "with model.latent_dim the coordinates are learned and it moves")
    init = str(cfg.get("context_init", "pca"))
    if init not in INITS:
        raise ValueError(f"model.context_init={init!r}, expected one of {INITS}")
    column = {str(g): j for j, g in enumerate(data.gene_names)}
    targets = [column.get(str(p), -1) for p in data.perturbations]
    gene_init = gene_axes(cells, dim, device) if init == "pca" else None
    context = GeneContext(len(data.gene_names), control_coordinates.shape[1], targets,
                          dim=dim, layers=int(cfg.get("context_layers", 2)),
                          heads=int(cfg.get("context_heads", 4)),
                          scope=str(cfg.get("context_scope", "all")),
                          gene_init=gene_init)
    with torch.no_grad():
        context.reference.copy_(control_coordinates.float().mean(dim=0).cpu())
    summary = {"dim": dim, "layers": int(cfg.get("context_layers", 2)),
               "heads": int(cfg.get("context_heads", 4)), "scope": context.scope,
               "init": init, "cells": int(len(cells)),
               "control cells": int(control_coordinates.shape[0]),
               "targets that are modelled genes": int(sum(t >= 0 for t in targets)),
               "parameters": int(sum(p.numel() for p in context.parameters()))}
    return context, summary
