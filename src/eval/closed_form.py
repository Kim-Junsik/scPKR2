"""A closed-form additive decomposition fitted on the training conditions only.

Per perturbation a, an effect vector w_a (gene space, relative to the control mean) from a
one-hot ridge over the training conditions' mean effects, as src/train/virtual.py builds the
virtual-set target - with one change: the rows of DOUBLES are weighted by how informative a
double is about its members.

WHY THE WEIGHTS. A double's departure from the sum of its members (its interaction) is not
noise of a fixed size: beside a strong perturbation it is large. On ComboSciPlex,
Panobinostat+Alvespimycin is Panobinostat alone (its effect hides Alvespimycin's), so an
unweighted ridge reads it as "Alvespimycin does nothing" and points the held-out
Alvespimycin single the wrong way. Treating the interaction's standard deviation as
proportional to the strongest member's effect gives each double the weight

    1 / (1 + (s_max / s0)^2),    s0 = the median effect size over perturbations,

where a member's size is its own training single when it has one and the unweighted
ridge's |w_a| otherwise. Singles keep weight 1 (no interaction). The double weights are
rescaled to mean 1, so they re-weight the doubles against each other without moving the
data against the penalty.

NOT TUNED ON A SCORED SET. The ridge strength is the one of src/train/virtual.ALPHAS with the
smallest leave-one-condition-out error over the training conditions - virtual.py's rule.
The weighting has no free parameter beyond the square.
"""

from __future__ import annotations

import numpy as np

from ..train import virtual


class EvidenceRidge:
    """effect(condition) -> the sum of its members' w_a; zero for a member never trained."""

    def __init__(self, stats, train_conditions: list[str], weighted: bool = True,
                 alpha: float | None = None):
        self.naming = stats.naming
        self.train = [c for c in train_conditions if stats.has(c)
                      and not self.naming.is_control(c)]
        self.perturbations = sorted({g for c in self.train for g in self.naming.genes(c)})
        self.index = {p: i for i, p in enumerate(self.perturbations)}
        self.n_genes = len(stats.control)
        self.X = np.zeros((len(self.train), len(self.perturbations)))
        for row, condition in enumerate(self.train):
            for gene in self.naming.genes(condition):
                self.X[row, self.index[gene]] = 1.0
        self.Y = np.stack([stats.delta(c) for c in self.train]).astype(np.float64)
        if alpha is None:
            errors = virtual.leave_one_out(self.X, self.Y)
            alpha = min(errors, key=errors.get)
        self.alpha = float(alpha)
        self.weights = np.ones(len(self.train))
        self.W = self._fit(self.weights)
        if weighted:
            self.weights = self.evidence_weights(self.W)
            self.W = self._fit(self.weights)

    def _fit(self, weights: np.ndarray) -> np.ndarray:
        xw = self.X * weights[:, None]
        gram = self.X.T @ xw + self.alpha * np.eye(len(self.perturbations))
        return np.linalg.solve(gram, xw.T @ self.Y)

    def evidence_weights(self, W: np.ndarray) -> np.ndarray:
        size = np.linalg.norm(W, axis=1)
        for row, condition in enumerate(self.train):
            if self.naming.is_single(condition):
                size[self.index[self.naming.genes(condition)[0]]] = np.linalg.norm(self.Y[row])
        s0 = float(np.median(size))
        weights = np.ones(len(self.train))
        doubles = [r for r, c in enumerate(self.train) if self.naming.is_double(c)]
        for row in doubles:
            strongest = max(size[self.index[g]] for g in self.naming.genes(self.train[row]))
            weights[row] = 1.0 / (1.0 + (strongest / max(s0, 1e-12)) ** 2)
        if doubles:
            weights[doubles] = weights[doubles] / weights[doubles].mean()
        return weights

    def effect(self, condition: str) -> np.ndarray:
        out = np.zeros(self.n_genes)
        for gene in self.naming.genes(condition):
            if gene in self.index:
                out += self.W[self.index[gene]]
        return out
