"""The co-expression perturbation encoder (model.coexpression_k > 0).

    r_gj  Pearson correlation of genes g and j over the cells training may see
    N(g)  the k genes with the largest |r_gj|, g itself left out
    h     gene states: a learned embedding per gene, plus (layers - 1) rounds of
          h_g <- h_g + GELU(W [h_g ; sum_{j in N(g)} r_gj h_j])
    m_a   = sum_{j in N(t_a)} r_{t_a j} h_j       t_a the gene perturbation a targets
    z_a   = MLP(m_a)
    c_a   = c_bar + E k_a + M z_a + delta_a       (models/operator.py; M starts at ZERO)

WHY. scDFM holds eight of the nine table cells this model loses (MSE and DS of every
block, Table 2 Single DE-Spearman, Table 3 Pearson delta). Its CRISPR encoder represents
perturbing gene X by X's own gene token, refined by cross-attention over a co-expression
graph of the TRAINING cells (top 30 by |r|, negative edges kept; scDFM
src/utils/utils.py build_gene_coexpression_graph). That graph carries what X does: 87 %
of Table 2's held-out singles (19-22 per fold) are a member of some training double, and
in those cells X is switched on, so the genes it moves co-vary with it. This model never
read that - its perturbation knowledge is the STRING graph, which knows nothing of this
dataset.

WHAT IS DIFFERENT FROM scDFM.
  - The edge weights are the signed correlations, not a 0/1 attention mask. A strong
    regulator's neighbours correlate strongly and a weak one's barely, so the SIZE of
    m_a says how much the perturbation moves - the quantity MSE, DS and the
    DE-Spearman counts turn on, and the one this model compresses (Table 2 Single slopes
    0.28-0.78; Norman needed its effects scaled x1.2-1.3).
  - X's own embedding never enters m_a: N(t_a) leaves t_a out. A held-out X is then
    represented by the genes around it, which training did reach, rather than by a row
    of its own that nothing trained.
  - It feeds the generator's shared-mode coefficients through M, which starts at zero,
    so a model with the encoder begins as the model without it, exactly.

centre = "condition" correlates each cell's deviation from its own condition's mean: the
covariation WITHIN a population, where cells that switched X on harder moved X's targets
further, instead of the differences BETWEEN conditions that dominate the plain r.

LEAK SURFACE. build_model's `rows`: the control and the training conditions, the same
cells Phi's standardisation reads. A held-out condition's cells never reach r.

COST. r over 5,029 genes and ~80,000 cells is one 5,029 x 5,029 Gram matrix, built in
chunks. Cached under assets/coexpression/ by what determines it, so scoring a run (and
every member of an ensemble) reads the graph training wrote instead of rebuilding it.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CENTRES = ("none", "condition")
CACHE_DIR = os.path.join("assets", "coexpression")
# The gene embedding's initial spread. Small, so m_a starts near zero and the first
# steps move M (whose gradient is z_a) before the embeddings (whose gradient is M^T ...).
EMBED_SCALE = 0.1


# ------------------------------------------------------------------- the graph

def coexpression_correlation(cells: np.ndarray, labels: np.ndarray | None = None,
                             device: str = "cpu", chunk: int = 8192) -> torch.Tensor:
    """r, [G, G] float32 on `device`. Genes with no variance get r = 0 with everything.

    `labels` (one per cell) centres each cell on its own label's mean first. The Gram
    matrix is accumulated in float64 over chunks of cells, so ~80,000 x 5,000 cells never
    have to sit on the device at once.
    """
    x = np.asarray(cells, dtype=np.float32)
    n, g = x.shape
    if n < 2:
        raise ValueError(f"a correlation needs at least two cells, got {n}")
    dev = torch.device(device)
    # Every cell is shifted by the overall mean before the Gram matrix. r does not change,
    # and E[x^2] - E[x]^2 no longer cancels in float32: a gene at mean 3 and spread 0.3
    # would otherwise lose most of its variance to rounding.
    shift = torch.from_numpy(x.mean(axis=0, dtype=np.float64).astype(np.float32)).to(dev)
    gram = torch.zeros(g, g, dtype=torch.float64, device=dev)
    total = torch.zeros(g, dtype=torch.float64, device=dev)
    groups = ([np.arange(n)] if labels is None
              else [np.flatnonzero(labels == value) for value in np.unique(labels)])
    for members in groups:
        group_sum = torch.zeros(g, dtype=torch.float64, device=dev)
        for start in range(0, len(members), chunk):
            block = torch.from_numpy(x[members[start:start + chunk]]).to(dev) - shift
            gram += (block.T @ block).double()
            group_sum += block.sum(dim=0).double()
        if labels is not None:
            # sum over the group of (x - mean)(x - mean)^T = Gram - n mean mean^T
            gram -= torch.outer(group_sum, group_sum) / len(members)
        else:
            total += group_sum
    covariance = gram / n
    if labels is None:
        mean = total / n
        covariance = covariance - torch.outer(mean, mean)
    spread = covariance.diagonal().clamp(min=0.0).sqrt()
    live = spread > 1e-8
    safe = torch.where(live, spread, torch.ones_like(spread))
    r = covariance / torch.outer(safe, safe)
    r = r * torch.outer(live, live).to(r.dtype)
    return r.clamp(-1.0, 1.0).float()


def top_neighbours(r: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(index [G, k] int64, weight [G, k] float32): per gene, its k largest |r|, itself
    excluded, the weight the signed r."""
    g = r.shape[0]
    if not 0 < k < g:
        raise ValueError(f"coexpression_k must be in 1..{g - 1} for {g} genes, got {k}")
    scored = r.abs().clone()
    scored.fill_diagonal_(-1.0)             # never its own neighbour
    index = scored.topk(k, dim=1).indices
    weight = r.gather(1, index)
    return index.cpu().numpy().astype(np.int64), weight.cpu().numpy().astype(np.float32)


def _cache_path(key: dict) -> str:
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{digest}.npz")


def cached_neighbours(key: dict, cells: np.ndarray, labels: np.ndarray | None, k: int,
                      device: str) -> tuple[np.ndarray, np.ndarray, str]:
    """top_neighbours of coexpression_correlation, read from the cache when `key` was
    seen before. Written atomically, so parallel runs on one fold cannot read half a
    file."""
    path = _cache_path(key)
    if os.path.exists(path):
        with np.load(path) as saved:
            return saved["index"], saved["weight"], path
    index, weight = top_neighbours(coexpression_correlation(cells, labels, device), k)
    os.makedirs(CACHE_DIR, exist_ok=True)
    temporary = f"{path[:-4]}.{os.getpid()}.tmp.npz"
    np.savez(temporary, index=index, weight=weight, key=json.dumps(key, sort_keys=True))
    os.replace(temporary, path)
    return index, weight, path


# ----------------------------------------------------------------- the encoder

class CoexpressionEncoder(nn.Module):
    """z_a for every perturbation a, each a gene of the modelled space."""

    def __init__(self, targets: Sequence[int], index, weight, dim: int = 64,
                 layers: int = 1):
        super().__init__()
        index = torch.as_tensor(np.asarray(index), dtype=torch.long)
        weight = torch.as_tensor(np.asarray(weight), dtype=torch.float32)
        if index.shape != weight.shape or index.dim() != 2:
            raise ValueError(f"neighbour index {tuple(index.shape)} and weight "
                             f"{tuple(weight.shape)} must be the same [genes, k]")
        targets = torch.as_tensor(list(targets), dtype=torch.long)
        n_genes = index.shape[0]
        if targets.numel() and (int(targets.min()) < 0 or int(targets.max()) >= n_genes):
            raise ValueError("every perturbation's target must be a gene of the graph")
        if int(layers) < 1:
            raise ValueError(f"coexpression_layers must be >= 1, got {layers}")
        self.dim = int(dim)
        # PERSISTENT, so a scored run uses the graph it was trained on.
        self.register_buffer("neighbour_index", index, persistent=True)
        self.register_buffer("neighbour_weight", weight, persistent=True)
        self.register_buffer("target", targets, persistent=True)
        self.embedding = nn.Parameter(torch.randn(n_genes, self.dim) * EMBED_SCALE)
        self.hidden = nn.ModuleList(nn.Linear(2 * self.dim, self.dim)
                                    for _ in range(int(layers) - 1))
        self.out = nn.Sequential(nn.Linear(self.dim, self.dim), nn.GELU(),
                                 nn.Linear(self.dim, self.dim))

    @property
    def n_perturbations(self) -> int:
        return int(self.target.numel())

    def aggregate(self, h: torch.Tensor, rows=None) -> torch.Tensor:
        """sum_{j in N(g)} r_gj h_j for the genes `rows` (all of them by default)."""
        index = self.neighbour_index if rows is None else self.neighbour_index[rows]
        weight = self.neighbour_weight if rows is None else self.neighbour_weight[rows]
        return (weight.unsqueeze(-1) * h[index]).sum(dim=-2)

    def states(self) -> torch.Tensor:
        """h, [G, dim]. The embedding itself with one layer."""
        h = self.embedding
        for layer in self.hidden:
            h = h + F.gelu(layer(torch.cat([h, self.aggregate(h)], dim=1)))
        return h

    def forward(self, perturbations) -> torch.Tensor:
        """z for one perturbation index ([dim]) or a tensor of them ([n, dim])."""
        rows = self.target[torch.as_tensor(perturbations, dtype=torch.long,
                                           device=self.target.device)]
        return self.out(self.aggregate(self.states(), rows))

    def extra_repr(self) -> str:
        return (f"genes={self.neighbour_index.shape[0]}, k={self.neighbour_index.shape[1]}, "
                f"perturbations={self.n_perturbations}, dim={self.dim}, "
                f"layers={len(self.hidden) + 1}")


# --------------------------------------------------------------- construction

def build_encoder(config: dict, data, rows: np.ndarray, cells: np.ndarray,
                  train_conditions: list[str], device: str
                  ) -> tuple[CoexpressionEncoder, dict]:
    """The encoder for build_model, and a summary for the training log.

    `rows` are the cells training may see and `cells` = data.x[rows], passed in because
    build_model already holds that copy.
    """
    cfg = config["model"]
    k = int(cfg.get("coexpression_k", 0))
    centre = str(cfg.get("coexpression_centre", "none"))
    if centre not in CENTRES:
        raise ValueError(f"unknown model.coexpression_centre {centre!r} "
                         f"({' | '.join(CENTRES)})")
    gene_index = {str(name): i for i, name in enumerate(data.gene_names)}
    missing = [p for p in data.perturbations if p not in gene_index]
    if missing:
        raise ValueError(f"model.coexpression_k needs every perturbation to be a gene of "
                         f"the modelled space; not genes: {missing[:5]}"
                         f"{' ...' if len(missing) > 5 else ''}")
    targets = [gene_index[p] for p in data.perturbations]

    labels = None
    if centre == "condition":
        label_of = np.full(data.x.shape[0], -1, dtype=np.int64)
        for number, condition in enumerate(sorted(data.rows)):
            label_of[data.rows[condition]] = number
        labels = label_of[rows]

    key = {"cache": str(config["data"].get("cache_h5ad")), "k": k, "centre": centre,
           "cells": int(len(rows)), "genes": int(cells.shape[1]),
           "conditions": sorted(train_conditions)}
    index, weight, path = cached_neighbours(key, cells, labels, k, device)
    encoder = CoexpressionEncoder(targets, index, weight,
                                  dim=int(cfg.get("coexpression_dim", 64)),
                                  layers=int(cfg.get("coexpression_layers", 1)))
    strength = np.abs(weight[targets]).sum(axis=1)
    summary = {"k": k, "centre": centre, "cells": int(len(rows)),
               "graph": path, "dim": encoder.dim, "layers": len(encoder.hidden) + 1,
               "target sum|r| median": float(np.median(strength)),
               "target sum|r| range": f"{strength.min():.2f} - {strength.max():.2f}"}
    return encoder, summary
