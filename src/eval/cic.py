"""Changes-in-changes realisation of the sample gate - eval.cic.

WHY. DE-Spearman (cell-eval's de_spearman_sig) counts, per perturbation, the genes a
Wilcoxon test calls different from the control cells, and correlates the counts with the
real ones. Under the sample gate every predicted cell is drawn afresh from (mu, q) by the
hurdle head, so a gene the perturbation leaves alone is still re-drawn, and wherever the
head's draw differs from a measured control cell - its zero rate, the spread of its
non-zero values - the test calls the gene different. Every perturbation then carries the
same floor of such genes and the counts stop following the effects
(scripts/de_rank.py).

WHAT. eval.cic = false is the head's draw as it is. true is changes-in-changes (Athey and
Imbens 2006): per gene, a control cell's value x is placed by its rank in the model's own
no-perturbation draw and moved to the same rank of the model's draw for the condition,

    out = Q_pert( F_null(x) ),

both draws made by the same model from the same control cells, in the readout's own form
(src/models/modulation.py, mu = x exp(u) + softplus(v)): at the rank u of x,

    x = 0                      out = Q_pert(u)          zero, or turned on
    x > 0, Q_pert(u) = 0       out = 0                  turned off
    x > 0, Q_pert(u) > 0       out = x Q_pert(u) / Q_null(u)

What the head draws differently from measured cells is in both Q_null and Q_pert and
cancels; what is left is the model's predicted change, applied to a measured cell. Where
the two draws agree a cell comes back as it went in, exactly. F_null of a zero is a range
(every zero of the null draw ties with it) and a uniform position inside it is drawn, so
a predicted rise in detection turns some zeros on, and a predicted fall turns the lowest
non-zero values off. No value goes above both x and the gene's largest condition draw.

The trained model, its mean and every soft-gate column are untouched: this is a
realisation of the sample gate only, built from two calls to model.predict, so it works
the same for a single run and a seed ensemble. Nothing reads a perturbed cell or a
held-out condition.
"""

from __future__ import annotations

import numpy as np
import torch


def changes_in_changes(source: np.ndarray, null: np.ndarray, perturbed: np.ndarray,
                       rng: np.random.Generator) -> np.ndarray:
    """source [n, G] control cells; null, perturbed [m, G] the model's draws -> [n, G].

    Per gene g the rank of x in the sorted null draw is a uniform pick among the draws
    tied with it, or, when no draw equals x, the first draw above it; the order statistics
    of that rank in the two draws are combined as the module docstring says. Every rank is
    a draw's own, so an exact zero of the draw is an exact zero here.
    """
    source = np.asarray(source, dtype=np.float64)
    null = np.sort(np.asarray(null, dtype=np.float64), axis=0)
    perturbed = np.sort(np.asarray(perturbed, dtype=np.float64), axis=0)
    if null.shape != perturbed.shape or null.shape[1] != source.shape[1]:
        raise ValueError(f"shapes disagree: source {source.shape}, null {null.shape}, "
                         f"perturbed {perturbed.shape}")
    if (source < 0).any() or (null < 0).any() or (perturbed < 0).any():
        raise ValueError("expression cannot be negative")
    m = null.shape[0]
    # searchsorted along the cell axis, every gene at once: [G, m] against [G, n].
    sorted_null = torch.from_numpy(np.ascontiguousarray(null.T))
    values = torch.from_numpy(np.ascontiguousarray(source.T))
    below = torch.searchsorted(sorted_null, values, side="left").numpy().T
    ties = torch.searchsorted(sorted_null, values, side="right").numpy().T - below
    rank = np.minimum(below + np.floor(rng.random(source.shape) * ties).astype(np.int64),
                      m - 1)
    q_null = np.take_along_axis(null, rank, axis=0)
    q_pert = np.take_along_axis(perturbed, rank, axis=0)
    ratio = np.divide(q_pert, q_null, out=np.ones_like(q_pert), where=q_null > 0)
    out = np.where(source > 0, np.where(q_pert > 0, source * ratio, 0.0), q_pert)
    out = np.minimum(out, np.maximum(source, perturbed[-1][None, :]))
    return out.astype(np.float32)


def coupled_prediction(model, source: np.ndarray, perturbations: list[int], device: str,
                       draws: int, rng: np.random.Generator,
                       chunk: int = 512) -> np.ndarray:
    """The model's prediction for `source` under eval.cic.

    `draws` sampled realisations of each source cell, with and without the perturbation,
    form the two empirical distributions. Draw r of the two uses the same random numbers
    (common random numbers), so where the model changes nothing the two draws agree cell
    for cell and the mapping returns x. The global torch generator is restored afterwards:
    the rest of an export draws what it drew before.
    """
    if model.head.gate_mode != "sample":
        raise ValueError(f"eval.cic realises the sample gate; this model's gate "
                         f"is {model.head.gate_mode!r}")
    model.eval()
    draws = max(int(draws), 1)
    seeds = rng.integers(0, 2 ** 62, size=draws)
    devices = [torch.device(device).index or 0] if str(device).startswith("cuda") else []
    null, perturbed = [], []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        for seed in seeds:
            for out, perts in ((null, []), (perturbed, perturbations)):
                torch.manual_seed(int(seed))
                pieces = []
                for start in range(0, source.shape[0], max(chunk, 1)):
                    x = torch.as_tensor(source[start:start + chunk], device=device)
                    pieces.append(model.predict(x, perts).cpu().numpy())
                out.append(np.concatenate(pieces, axis=0))
    return changes_in_changes(source, np.concatenate(null), np.concatenate(perturbed), rng)
