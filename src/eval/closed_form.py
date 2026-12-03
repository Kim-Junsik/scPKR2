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

where a member's size is its own training single when it has one and the current fit's
|w_a| otherwise. Singles keep weight 1 (no interaction). The double weights are rescaled
to mean 1, so they re-weight the doubles against each other without moving the data
against the penalty. Weights and fit are iterated to their fixed point.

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
                 alpha: float | None = None, max_rounds: int = 20):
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
        self.rounds = 0
        if weighted:
            # The weights depend on the sizes the fit gives, so they are iterated to their
            # fixed point (two or three rounds on Norman and ComboSciPlex).
            for self.rounds in range(1, max_rounds + 1):
                weights = self.evidence_weights(self.W)
                change = float(np.abs(weights - self.weights).max())
                self.weights = weights
                self.W = self._fit(self.weights)
                if change < 1e-6:
                    break
        self.measured_alone = {self.naming.genes(c)[0] for c in self.train
                               if self.naming.is_single(c)}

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

    def covered(self, condition: str) -> bool:
        """Every member occurs in some training condition, so its w_a is estimated."""
        return all(g in self.index for g in self.naming.genes(condition))

    def unmeasured(self, condition: str) -> bool:
        """Some member was never given alone in training: its effect is only known through
        how the combinations it occurs in were split - the case this estimator is for."""
        return any(g not in self.measured_alone for g in self.naming.genes(condition))

    def effect(self, condition: str) -> np.ndarray:
        out = np.zeros(self.n_genes)
        for gene in self.naming.genes(condition):
            if gene in self.index:
                out += self.W[self.index[gene]]
        return out

    def table(self, vocabulary: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Per entry of a perturbation vocabulary: its w_a ([V, G], zero when never trained)
        and whether it was trained ([V] bool) - what the model's predict() indexes."""
        W = np.zeros((len(vocabulary), self.n_genes))
        known = np.zeros(len(vocabulary), dtype=bool)
        for row, name in enumerate(vocabulary):
            if name in self.index:
                W[row] = self.W[self.index[name]]
                known[row] = True
        return W, known


_FITTED: dict[tuple, EvidenceRidge] = {}


def fitted(stats, train_conditions: list[str], alpha: float | None = None) -> EvidenceRidge:
    """One fit per (data, training conditions, alpha) in a process: the members of a seed
    ensemble share their split, so they share the ridge."""
    key = (id(stats), tuple(train_conditions), alpha)
    if key not in _FITTED:
        _FITTED[key] = EvidenceRidge(stats, train_conditions, alpha=alpha)
    return _FITTED[key]
