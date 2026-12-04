"""Export predictions in the form cell-eval 0.5.42 consumes.

cell-eval lives in a separate Python 3.11 environment (.env-celleval) because it
pulls in a dependency set that conflicts with this project's. So the work is split
in two: this module runs inside the training environment and writes two .h5ad
files, and scripts/run_celleval.py then invokes the other interpreter on them.

Protocol note. The handoff spec's external comparison evaluates on all 19,264
genes, but this model predicts the 3,074-gene modelled space, so the export is
that space. Numbers are therefore comparable BETWEEN our runs, and comparable to
scDFM only after scDFM is re-scored on the same gene set - they are not directly
comparable to the published table.
"""

from __future__ import annotations

import numpy as np
import anndata as ad
import pandas as pd

from ..data.dataset import condition_genes
from .cic import coupled_prediction
from .predict import predict_cells
from .sources import Sources

# cell-eval's own vocabulary: the control level is a named perturbation, and the
# column holding it has a fixed name.
PERT_COL = "target"
CONTROL_LABEL = "non-targeting"


def to_celleval_label(condition: str, naming) -> str:
    """'AHR+FEV' stays as is; 'AHR+ctrl' becomes 'AHR'; the control becomes
    cell-eval's own control level name."""
    genes = naming.genes(condition)
    if not genes:
        return CONTROL_LABEL
    return "+".join(genes)


def build_pair(model, data, fold: dict, config: dict,
               rng: np.random.Generator, max_cells: int | None = None,
               genes: np.ndarray | None = None,
               predictor=None,
               pred_cells: int | None = None,
               conditions: list | None = None) -> tuple[ad.AnnData, ad.AnnData]:
    """Predicted and real AnnData over the fold's test conditions plus control.

    For every test condition the prediction transports control cells, matched in count
    to the real condition (or `pred_cells` of them) - a fresh random sample each time, or
    under eval.source_cells = "matched" the same representative cells for every condition
    (src/eval/sources.py).
    """
    # No n_integration_steps: the field is linear in Phi, so the flow map is one
    # matrix exponential and there is no integrator anywhere in this model.
    device = config["train"]["device"]
    control_cells = data.cells(data.control_condition)
    if max_cells:
        keep = rng.choice(control_cells.shape[0],
                          size=min(max_cells, control_cells.shape[0]), replace=False)
        control_cells = control_cells[keep]
    sources = Sources(control_cells, config, rng)
    # eval.cic (src/eval/cic.py). Its random numbers come from a generator of its own, so
    # the real side's subsampling draws what it drew without it.
    cic = bool(config["eval"].get("cic", False))
    cic_rng = np.random.default_rng([int(config["eval"].get("seed", 0)), 1])

    pred_blocks, pred_labels = [], []
    real_blocks, real_labels = [], []

    # Control appears on both sides: cell-eval needs it to form its deltas.
    pred_blocks.append(control_cells)
    pred_labels += [CONTROL_LABEL] * control_cells.shape[0]
    real_blocks.append(control_cells)
    real_labels += [CONTROL_LABEL] * control_cells.shape[0]

    # `conditions` restricts the export to one block of the held-out set. Two of the
    # reported columns are computed over EVERY perturbation in the scored file - the
    # count correlation behind DE-Spearman, and the discrimination score's ranking - so
    # a table that reports singles and doubles separately needs them scored separately.
    for condition in (fold["test"] if conditions is None else conditions):
        if condition not in data.rows:
            continue
        real = data.cells(condition)
        if max_cells and real.shape[0] > max_cells:
            real = real[rng.choice(real.shape[0], size=max_cells, replace=False)]
        # `pred_cells` fixes how many cells are PREDICTED per condition, while the real
        # side keeps every cell. scDFM's own test() does exactly that with 128
        # (src/script/run.py: `N = 128; source = source[idx][:N]`), and every row of the
        # published tables that came out of it was scored that way. Matching the real
        # count instead - several hundred - gives a quieter fold-change estimate, and
        # the Additive baseline then reads DE-Spearman 0.6286 here against 0.5564 in
        # the paper.
        n = real.shape[0] if pred_cells is None else int(pred_cells)
        pick = sources.pick(n)
        n_real = real.shape[0]
        # `predictor` swaps the model for a reference prediction - the control itself,
        # or the true singles added - written through the SAME export, so a published
        # baseline row can be reproduced by the same scorer before any model column
        # scored by it is believed. None from it means "cannot be formed for this
        # condition", and the condition is then left out of both sides.
        if predictor is not None:
            predicted = predictor(control_cells[pick], condition)
            if predicted is None:
                continue
        elif cic:
            predicted = coupled_prediction(
                model, control_cells[pick],
                [data.pert_index[g] for g in condition_genes(condition, data.naming)],
                device, int(config["eval"].get("cic_draws", 8)), cic_rng)
        else:
            predicted = predict_cells(model, control_cells[pick], condition,
                                      data.pert_index, device, data.naming)
        label = to_celleval_label(condition, data.naming)
        pred_blocks.append(predicted)
        pred_labels += [label] * n
        real_blocks.append(real)
        real_labels += [label] * n_real

    def assemble(blocks, labels):
        matrix = np.concatenate(blocks, axis=0).astype(np.float32)
        names = data.gene_names
        if genes is not None:
            # Subset AFTER transport, not before: the model needs its full input
            # space to predict at all, and only the scoring is restricted.
            matrix, names = matrix[:, genes], names[genes]
        obs = pd.DataFrame({PERT_COL: pd.Categorical(labels)},
                           index=[f"cell{i}" for i in range(matrix.shape[0])])
        var = pd.DataFrame(index=pd.Index(names))
        return ad.AnnData(X=matrix, obs=obs, var=var)

    return assemble(pred_blocks, pred_labels), assemble(real_blocks, real_labels)


def export(model, data, fold: dict, config: dict, out_dir: str,
           rng: np.random.Generator, max_cells: int | None = None,
           genes: np.ndarray | None = None, predictor=None,
           pred_cells: int | None = None,
           conditions: list | None = None) -> dict[str, str]:
    import os
    os.makedirs(out_dir, exist_ok=True)
    adata_pred, adata_real = build_pair(model, data, fold, config, rng,
                                        max_cells, genes, predictor, pred_cells,
                                        conditions)
    paths = {"pred": os.path.join(out_dir, "pred.h5ad"),
             "real": os.path.join(out_dir, "real.h5ad")}
    adata_pred.write_h5ad(paths["pred"])
    adata_real.write_h5ad(paths["real"])
    paths["n_cells"] = str(adata_pred.n_obs)
    paths["n_conditions"] = str(adata_pred.obs[PERT_COL].nunique())
    paths["n_genes"] = str(adata_pred.n_vars)
    return paths
