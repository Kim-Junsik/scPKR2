"""Virtual sets: combinations nobody measured, asked to compose - src/config.py train.virtual_weight.

A training double is fitted freely, interaction included. What that fit says about a pair
it never saw is whatever the generators' cross terms happen to give: on the training doubles
the predicted effect points the right way (cosine 1.00), on held-out ones it does not (0.93).
Nothing in the loss asks the cross terms of an unseen pair to be anything in particular.

This term does. Each step also draws one perturbation set that no training condition holds,
and charges the predicted mean's squared distance to

    max(m_ctrl + sum_a w_a, 0)

with w the ridge composition fitted on the TRAINING conditions. Where there is data the model
still fits the data; where there is none, it is told to compose.

WHAT THE POOL HOLDS. Every single and pair of perturbations that occur in training, except
the sets training conditions hold and every held-out set - validation, test and excluded
alike. No held-out condition's cells, mean or name enters the loss.

THE RIDGE STRENGTH IS NOT TUNED BY HAND. It is the one of ALPHAS with the smallest
leave-one-condition-out error over the training conditions, over every modelled gene (never
the scored ones), counting only conditions whose perturbations all occur in another training
condition: leaving out the only condition a perturbation occurs in measures nothing.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch

from ..data import splits

ALPHAS = (0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)


def one_hot(conditions: list[str], perturbations: list[str], naming) -> np.ndarray:
    index = {p: i for i, p in enumerate(perturbations)}
    x = np.zeros((len(conditions), len(perturbations)))
    for row, condition in enumerate(conditions):
        for name in naming.genes(condition):
            x[row, index[name]] = 1.0
    return x


def ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y)


def leave_one_out(x: np.ndarray, y: np.ndarray, alphas=ALPHAS) -> dict[float, float]:
    """alpha -> mean squared norm of the left-out condition's error, closed form.

    The residual of a ridge fit that never saw row i is r_i / (1 - H_ii), so the whole
    sweep is one solve per alpha.
    """
    counts = x.sum(axis=0)
    usable = np.array([bool((counts[row > 0] >= 2).all()) for row in x])
    if not usable.any():
        raise SystemExit("train.virtual_weight: no training condition can be left out "
                         "(every one holds a perturbation seen nowhere else), so the ridge "
                         "strength cannot be chosen")
    out = {}
    for alpha in alphas:
        hat = x @ np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T)
        left_out = (y - hat @ y) / (1.0 - np.diag(hat))[:, None]
        out[float(alpha)] = float((left_out[usable] ** 2).sum(axis=1).mean())
    return out


class VirtualSets:
    """The pool of unmeasured sets and what each is asked to look like."""

    def __init__(self, data, stats, conditions: list[str], config: dict, device: str,
                 log=lambda message: None):
        naming = data.naming
        self.perturbations = sorted({p for c in conditions for p in naming.genes(c)})
        x = one_hot(conditions, self.perturbations, naming)
        y = np.stack([stats.mean[c] - stats.control for c in conditions]).astype(np.float64)
        errors = leave_one_out(x, y)
        self.alpha = min(errors, key=errors.get)
        weights = ridge(x, y, self.alpha)

        fold = splits.folds(config, config["split"]["method"])[config["split"]["fold"]]
        taken = {frozenset(naming.genes(c))
                 for c in [*conditions, *fold["test"], *fold.get("excluded", ()),
                           *fold.get("held_out_singles", ())]}
        pool = [s for k in (1, 2) for s in itertools.combinations(self.perturbations, k)
                if frozenset(s) not in taken]
        if not pool:
            raise SystemExit("train.virtual_weight: every set of training perturbations is "
                             "either measured or held out, so there is none to draw")
        # A pool of 4,900 pairs and 10 singles drawn uniformly would visit a single once in
        # 500 steps. The order is drawn first: a single as often as singles are unmeasured,
        # and never more than half the time.
        self.singles = [s for s in pool if len(s) == 1]
        self.pairs = [s for s in pool if len(s) == 2]
        share = len(self.singles) / len(self.perturbations)
        self.single_share = 1.0 if not self.pairs else min(0.5, share)

        self.weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
        self.control = torch.as_tensor(stats.control, dtype=torch.float32, device=device)
        self.row = {p: i for i, p in enumerate(self.perturbations)}
        self.pert_index = data.pert_index
        # Its own stream: switching the term on must not change which control and target
        # cells, or which OT pairs, the rest of training draws.
        self.rng = np.random.default_rng([int(config["train"]["seed"]), 7919])
        log(f"  virtual sets: {len(self.singles)} singles and {len(self.pairs)} pairs "
            f"(single share {self.single_share:.2f}), ridge alpha {self.alpha:g} by "
            f"leave-one-out over {len(conditions)} training conditions ("
            + ", ".join(f"{a:g}: {e:.3f}" for a, e in errors.items()) + ")")

    def target(self, names) -> torch.Tensor:
        """max(m_ctrl + sum_a w_a, 0), [G]: a mean expression cannot be negative."""
        total = self.control + sum(self.weights[self.row[name]] for name in names)
        return total.clamp_min(0.0)

    def draw(self) -> tuple[list[int], torch.Tensor]:
        pool = (self.singles if self.singles and self.rng.random() < self.single_share
                else self.pairs)
        names = pool[int(self.rng.integers(len(pool)))]
        return [self.pert_index[name] for name in names], self.target(names)
