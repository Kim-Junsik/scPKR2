"""Which control cells a prediction transports - src/config.py eval.source_cells.

A predicted condition is the model applied to control cells, so the predicted mean carries
the sampled cells' own departure from the mean of the control population. Drawn at random,
128 cells per condition (scDFM's test() protocol, which the tables follow) depart from it
by about as much as a weak perturbation's whole effect, and every mean-based column reads
that departure as error: on t1v (seed 0, the same trained model) the 128-cell MSE was
0.00242 against 0.00203 when every control cell was transported.

"random"   a fresh uniform draw per condition, as before. The default.
"matched"  ONE order of the control cells, built greedily so that every prefix's mean is as
           close as it can get to the mean of ALL control cells over every modelled gene
           (herding with a linear kernel). A condition predicted from n cells transports
           the first n, so all conditions start from the same, representative cells.

The order reads the control cells and nothing else: no perturbed cell, no held-out
condition and not the scored gene subset. It is deterministic and consumes no random
numbers, so the rest of an export (the real side's subsampling, the sample gate) draws
exactly what it drew before.
"""

from __future__ import annotations

import numpy as np
import torch

MODES = ("random", "matched")


def matched_order(cells: np.ndarray, count: int, device: str = "cpu") -> np.ndarray:
    """The first `count` cells of the greedy order: step k adds the cell that brings the
    mean of the k chosen closest to the mean of all of them.

    With y = x - mean, the next cell minimises ||S + y_c||^2 = ||y_c||^2 + 2 y_c.S + const,
    S the sum of the chosen y. float64: candidates differ in the last digits of a float32.
    """
    count = min(int(count), cells.shape[0])
    y = torch.as_tensor(np.asarray(cells), dtype=torch.float64, device=device)
    y = y - y.mean(dim=0, keepdim=True)
    norms = (y * y).sum(dim=1)
    total = torch.zeros(y.shape[1], dtype=torch.float64, device=device)
    taken = torch.zeros(y.shape[0], dtype=torch.bool, device=device)
    order = []
    for _ in range(count):
        cost = norms + 2.0 * (y @ total)
        cost[taken] = float("inf")
        index = int(torch.argmin(cost))
        order.append(index)
        taken[index] = True
        total += y[index]
    return np.asarray(order, dtype=np.int64)


class Sources:
    """pick(n): the row indices of the control cells one condition transports."""

    def __init__(self, control: np.ndarray, config: dict, rng: np.random.Generator):
        self.mode = config["eval"].get("source_cells", "random")
        if self.mode not in MODES:
            raise ValueError(f"eval.source_cells must be one of {MODES}, got {self.mode!r}")
        self.control = control
        self.rng = rng
        # The device the export transports on (build_pair reads train.device); the order
        # is the same on any device, float64 throughout.
        self.device = str(config["train"].get("device", "cpu"))
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.order = np.empty(0, dtype=np.int64)

    def pick(self, n: int) -> np.ndarray:
        total = self.control.shape[0]
        if self.mode == "random":
            # Exactly the call the export and the L2 pass made before the option existed.
            return self.rng.choice(total, size=n, replace=total < n)
        whole, rest = divmod(int(n), total)
        if rest > self.order.size:
            # Greedy prefixes are nested, so the longest one asked for serves every n.
            self.order = matched_order(self.control, rest, self.device)
        # More cells than the control holds: every cell once per whole pass, then the
        # matched prefix for the remainder.
        return np.concatenate([np.tile(np.arange(total), whole), self.order[:rest]])
