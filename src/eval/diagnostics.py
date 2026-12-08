"""Rebuild a finished run, and measure what its two terms actually did.

measure_transport here reports something scPKFM could not: the prediction splits into an
additive component and a learned residual, so the diagnostics can say whether the
learned term did anything and whether it pointed the right way. `residual_cos` is the
number to read - it is the per-condition version of what resid_R2 pools, and it answers
"is the residual right?" rather than "is the total error small?", which the additive
component already makes small on its own.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from ..data.conventions import ConditionNaming
from ..data.dataset import PerturbationData
from ..data import splits
from ..data.knowledge import knowledge_matrix
from ..models.coexpression import build_encoder
from ..models.context import build_context
from ..models.drugs import build_drug_encoder
from ..models.graph import generator_mask
from ..models.model import PathwayModulation
from ..models.observables import Observables
from . import baselines
from .baselines import ConditionMeans, training_conditions
from .conditions import condition_groups, scdfm_eval_genes  # re-exported for callers
from .predict import condition_residual, predict_cells
from .sources import Sources

_DATASETS: dict = {}

__all__ = ["condition_groups", "scdfm_eval_genes", "load_run", "measure_transport",
           "ridge_weights", "training_rows"]


def _dataset(config: dict):
    """PerturbationData + ConditionMeans, shared across runs of one dataset.

    Keyed on what determines them rather than on the run, so a run pointing at a
    different cache or naming convention still builds its own instead of silently
    reusing the wrong cells.
    """
    data_cfg = config["data"]
    key = (data_cfg["cache_h5ad"], data_cfg.get("control_label", "ctrl"),
           data_cfg.get("condition_separator", "+"))
    if key not in _DATASETS:
        naming = ConditionNaming.from_config(config)
        data = PerturbationData(data_cfg["cache_h5ad"], naming=naming)
        labels = np.empty(data.x.shape[0], dtype=object)
        for condition, rows in data.rows.items():
            labels[rows] = condition
        _DATASETS[key] = (data, ConditionMeans(data.x, labels, naming))
    return _DATASETS[key]


def training_rows(data, train_conditions: list[str]) -> np.ndarray:
    """Every cell the model is allowed to see, control included.

    Phi's standardisation and its anchor ranking both read cells, so this is the leak
    surface and it has exactly one definition. A held-out condition's cells must never
    reach it, as they must never reach gene selection or the splits.
    """
    wanted = [data.rows[c] for c in train_conditions if c in data.rows]
    wanted.append(data.control_rows)
    return np.unique(np.concatenate(wanted))


def ridge_weights(config: dict, data, stats, train_conditions: list[str]) -> np.ndarray:
    """w_a as [P, G], ordered by data.perturbations.

    A perturbation the ridge cannot cover - one appearing in no training condition at
    all - gets zeros, so the model predicts the control for it unchanged. That is what
    scPKFM also did by accident, its operator staying at its zero initialisation, and it
    accounted for 10-15 % of Table 2's Single block. Here it is explicit.
    """
    naming = data.naming
    perturbations = sorted({g for c in stats.mean for g in naming.genes(c)})
    fit = baselines.fit_ridge_additive(
        stats, train_conditions, perturbations,
        alpha=config["model"]["additive_alpha"],
        weight_by_cells=config["eval"]["ridge_weight_by_cells"])
    weights = np.zeros((data.n_perturbations, data.n_genes), dtype=np.float32)
    for name in data.perturbations:
        if name in fit["covered"]:
            weights[data.pert_index[name]] = fit["w"][fit["index"][name]]
    return weights


def build_model(config: dict, data, stats, fold: dict, method: str, device: str):
    """The model for this config, and the pieces it needs from the data.

    Used both by training and by load_run, so a scored model is assembled exactly as a
    trained one was. The observables and the ridge fit are REBUILT from the data rather
    than unpickled - they are deterministic functions of the config and the training
    rows - and load_state_dict then overwrites both with the run's own saved tensors, so
    the rebuild only has to get the shapes right.
    """
    train_conditions = training_conditions(stats, fold, method)
    # Applied HERE because build_model is the only place training conditions are
    # chosen, so the ridge fit, the observables' standardisation and the training
    # loop all see the same reduced set. Config-driven and seeded, so a scored run
    # reconstructs exactly the subset it was trained on.
    train_conditions = baselines.subsample_conditions(
        train_conditions, data.naming,
        float(config["split"].get("train_condition_fraction", 1.0)),
        int(config["split"].get("train_condition_seed", 0)))
    rows = training_rows(data, train_conditions)
    observables = Observables(config, data.gene_names, data.x, rows, data.perturbations)
    weights = ridge_weights(config, data, stats, train_conditions)
    cells = data.x[rows]
    detected = cells > 0
    counts = detected.sum(axis=0)
    detection = torch.from_numpy((counts / max(len(rows), 1)).astype(np.float32))
    # Per-gene spread of the NON-ZERO values, which is what the magnitude models: a
    # gene detected in 5 % of cells has magnitudes around 20 times its overall mean, so
    # a unit spread would be neither the right size nor comparable between two genes.
    total = np.where(detected, cells, 0.0).sum(axis=0)
    conditional_mean = total / np.maximum(counts, 1)
    variance = (np.where(detected, (cells - conditional_mean) ** 2, 0.0).sum(axis=0)
                / np.maximum(counts - 1, 1))
    dispersion = torch.from_numpy(np.sqrt(np.maximum(variance, 1e-6)).astype(np.float32))
    # The largest value each gene reaches in the cells training is allowed to see.
    # Leak surface is the same one `rows` already defines, so a held-out condition
    # cannot raise it.
    # The ceiling is a FLOOR ON q, not a cap on the magnitude - see modulation.py. Same
    # leak surface as `rows` already defines, so a held-out condition cannot raise it.
    ceiling = torch.from_numpy(cells.max(axis=0).astype(np.float32))
    log_ratio = None
    if config["model"].get("init_from_ridge"):
        if not config["model"].get("direct_gene_term"):
            raise ValueError(
                "model.init_from_ridge needs model.direct_gene_term: the fitted fold "
                "changes are per perturbation, and without that term there is nowhere "
                "to put them.")
        # Same training conditions as every other fit here, so the leak surface does not
        # change by turning this on.
        log_ratio = baselines.fit_ridge_log_ratio(
            stats, train_conditions, data.perturbations,
            alpha=float(config["model"]["additive_alpha"]))["u"]
    graph_mask, graph_summary = None, None
    if config["model"].get("response", "mlp") == "generator":
        control_phi = None
        if config["model"].get("generator_mask", "none") == "correlation":
            # Control cells only, and only the ones training may see - the same leak
            # surface `rows` defines, which every control cell is inside.
            with torch.no_grad():
                control_phi = observables(torch.as_tensor(
                    np.asarray(data.x[data.control_rows], dtype=np.float32))).numpy()
        # Built only when a graph is asked for. With none the generator makes its own
        # all-ones mask at ITS size - which with learned coordinates (DESIGN_HYBRID.md)
        # is larger than the KEGG block this function would size it to.
        if config["model"].get("generator_mask", "none") != "none":
            graph_mask, graph_summary = generator_mask(
                config, observables, control_phi,
                bool(config["model"].get("generator_constant", True)))
        else:
            graph_mask, graph_summary = None, {"kind": "none"}
    knowledge, knowledge_summary = None, None
    coexpression, coexpression_summary = None, None
    context, context_summary = None, None
    drug, drug_summary = None, None
    if config["model"].get("response", "mlp") == "generator":
        knowledge, knowledge_summary = knowledge_matrix(config, data.perturbations)
        if int(config["model"].get("coexpression_k", 0)) > 0:
            # The same cells as Phi's standardisation: `rows`, so the same leak surface.
            coexpression, coexpression_summary = build_encoder(
                config, data, rows, cells, train_conditions, device)
        if int(config["model"].get("context_dim", 0)) > 0:
            # p_bar from the control cells, which are all inside `rows`; the gene
            # embeddings from `rows` itself. Same leak surface as everything above.
            with torch.no_grad():
                control_coordinates = observables(torch.as_tensor(
                    np.asarray(data.x[data.control_rows], dtype=np.float32)))
            context, context_summary = build_context(config, data, cells,
                                                     control_coordinates, device)
        if str(config["model"].get("drug_encoder", "none")) != "none":
            # Structure only: fixed bits per drug, no cells, so no leak surface.
            drug, drug_summary = build_drug_encoder(config, list(data.perturbations))
    model = PathwayModulation(config, observables, data.n_perturbations,
                              detection, dispersion, ceiling, log_ratio,
                              graph_mask=graph_mask, graph_summary=graph_summary,
                              knowledge=knowledge,
                              knowledge_summary=knowledge_summary,
                              coexpression=coexpression,
                              coexpression_summary=coexpression_summary,
                              context=context,
                              context_summary=context_summary,
                              drug=drug, drug_summary=drug_summary).to(device)
    operators = getattr(model.modulation, "operators", None)
    if operators is not None and operators.has_knowledge:
        # Which perturbations training may see - the same train_conditions everything
        # above was fitted on. An unseen one is predicted from its encoders alone.
        seen = torch.zeros(data.n_perturbations, dtype=torch.bool)
        for condition in train_conditions:
            for gene in data.naming.genes(condition):
                if gene in data.pert_index:
                    seen[data.pert_index[gene]] = True
        operators.seen.copy_(seen.to(device))
        for summary in (knowledge_summary, coexpression_summary, drug_summary):
            if summary is not None and summary.get("kind") != "none":
                summary["seen"] = int(seen.sum())
    model.head.realisation = str(config["eval"].get("realisation", "gamma"))
    forced = config["eval"].get("bound_mean")
    if forced is not None:
        model.modulation.bound_mean = bool(forced)
    return model, train_conditions, rows


def load_run(run_dir: str, device: str = "cpu", gate: str | None = None,
             checkpoint_name: str = "checkpoint.pt",
             eval_overrides: dict | None = None):
    """Rebuild a finished run from its checkpoint.

    `gate` overrides model.hurdle_gate for THIS load only. The gate decides how the head
    realises the binary event at INFERENCE and appears in no training loss, so scoring a
    run under a different one re-reads the same weights rather than changing the model.

    Defaults to cpu: these are cheap and the usual reason to run them is that a sweep is
    occupying the gpu.

    The returned data and stats are SHARED between calls. Nothing here writes to them,
    but a caller that wants to mutate them must copy first.

    A folder holding ensemble.json instead of a checkpoint is a seed ensemble
    (src/eval/ensemble.py): every member is loaded with the same gate and overrides, they
    must share split and data, and the model returned predicts their combination.
    """
    from .ensemble import EnsembleModel, is_ensemble, members_of

    if is_ensemble(run_dir):
        import time

        loaded, paths = [], members_of(run_dir)
        for index, member in enumerate(paths, start=1):
            start = time.time()
            loaded.append(load_run(member, device, gate, checkpoint_name, eval_overrides))
            print(f"  member {index}/{len(paths)} {os.path.basename(member)} loaded "
                  f"({time.time() - start:.0f} s)", flush=True)
        config = loaded[0][0]
        for other in loaded[1:]:
            if (other[0]["split"] != config["split"]
                    or other[0]["data"].get("cache_h5ad") != config["data"].get("cache_h5ad")):
                raise ValueError(f"{run_dir}: members differ in split or data")
        _, data, stats, fold, _ = loaded[0]
        model = EnsembleModel([entry[4] for entry in loaded])
        model.eval()
        return config, data, stats, fold, model

    checkpoint = torch.load(os.path.join(run_dir, checkpoint_name),
                            map_location=device, weights_only=False)
    config = checkpoint["config"]
    config["train"]["device"] = config["eval"]["device"] = device
    if gate:
        config["model"]["hurdle_gate"] = gate
    # The per-condition calibration is fitted on the validation folds AFTER training, so the
    # checkpoint's config cannot carry it and a scored run has to be told. Only config["eval"]
    # keys may be overridden here: anything under model or train would change what the saved
    # weights mean, and load_state_dict would either fail or quietly reinterpret them.
    #
    # Checked against the CURRENT defaults, not against the checkpoint's own config. An
    # inference-time key added after a run was trained - the calibration, the realisation
    # cap - is absent from that run's saved config by definition, so checking there
    # rejected exactly the keys this mechanism exists to pass. A typo is still caught,
    # since src/config.py is where every key is declared.
    if eval_overrides:
        from .. import config as config_module

        known = set(config_module.DEFAULTS["eval"]) | set(config["eval"])
        unknown = set(eval_overrides) - known
        if unknown:
            raise ValueError(f"eval_overrides has keys src/config.py does not define: "
                             f"{sorted(unknown)}")
        config["eval"].update(eval_overrides)

    data, stats = _dataset(config)
    method = config["split"]["method"]
    fold = splits.folds(config, method)[config["split"]["fold"]]
    model, _, _ = build_model(config, data, stats, fold, method, device)
    model.load_state_dict(checkpoint["model"])
    if float(config["eval"].get("closed_form") or 0.0):
        attach_closed_form(model, config, data, stats, fold, method)
    model.eval()
    return config, data, stats, fold, model


def attach_closed_form(model, config: dict, data, stats, fold: dict, method: str) -> None:
    """eval.closed_form: the evidence ridge (src/eval/closed_form.py) on the training
    conditions build_model trained on, as a table over the model's perturbation indices."""
    from .closed_form import fitted

    train = baselines.subsample_conditions(
        training_conditions(stats, fold, method), data.naming,
        float(config["split"].get("train_condition_fraction", 1.0)),
        int(config["split"].get("train_condition_seed", 0)))
    alpha = config["eval"].get("closed_form_alpha")
    ridge = fitted(stats, train, None if alpha is None else float(alpha))
    effects, known = ridge.table(list(data.perturbations))
    model.attach_closed_form(torch.from_numpy(effects), torch.from_numpy(known),
                             torch.from_numpy(np.asarray(stats.control, dtype=np.float64)))
    print(f"  closed form attached: beta {config['eval']['closed_form']:g}, alpha "
          f"{ridge.alpha:g}, {int(known.sum())}/{len(known)} perturbations known", flush=True)


def _ratio(predicted: np.ndarray, true: np.ndarray) -> float:
    norm = float(np.linalg.norm(true))
    return float(np.linalg.norm(predicted)) / norm if norm else float("nan")


def _cosine(predicted: np.ndarray, true: np.ndarray) -> float:
    scale = float(np.linalg.norm(predicted)) * float(np.linalg.norm(true))
    return float(predicted @ true) / scale if scale else float("nan")


@torch.no_grad()
def measure_transport(model, data, stats, conditions: list[str], config,
                      rng: np.random.Generator, device: str, n_cells: int,
                      genes: np.ndarray | None = None,
                      chunk: int = 512) -> list[dict]:
    """Per condition: where the prediction went, and which term took it there.

    Reported as ratios and cosines against the TRUE quantity rather than as error norms,
    because the two failures look identical in a norm: a term that reaches 40 % of the
    way and one that overshoots to 160 % both score badly and only the ratio says which.

    THE COLUMN TO READ IS `residual_cos`. The additive component already makes the total
    error small - it is ridge_additive, which beats both published models on two of four
    tables - so `l2` and `gene_cos` move slowly and say little about what was learned.
    `residual_cos` asks the only question the learned term is responsible for: does the
    predicted residual point along the true one? It is the per-condition form of what
    resid_R2 pools, and it is zero at initialisation by construction.
    """
    control = data.cells(data.control_condition)
    sources = Sources(control, config, rng)
    rows = []
    for condition in conditions:
        if condition == data.control_condition or not stats.has(condition):
            continue
        # n_cells <= 0 predicts as many cells as the condition has real ones, N_p in
        # scDFM's eq. (15). The five cell-eval columns use 128 (their test() hard-codes
        # N = 128), but no released code computes L2, so eq. (15) is its only definition.
        size = int(stats.n[condition]) if n_cells <= 0 else n_cells
        pick = sources.pick(min(size, control.shape[0]))
        sample = control[pick]
        perturbations = [data.pert_index[g] for g in data.naming.genes(condition)]

        additive = model.additive(perturbations).cpu().numpy()
        # Through the same helper predict_cells uses, so the residual reported here is the
        # one the L2 below was computed from rather than a second, separately scaled copy.
        raw_residual, scale = condition_residual(model, sample, perturbations, device, chunk)
        residual = scale * raw_residual
        observable_parts = []
        for start in range(0, sample.shape[0], max(chunk, 1)):
            x = torch.as_tensor(sample[start:start + chunk], device=device)
            observable_parts.append(
                model.observable_displacement(x, perturbations).cpu().numpy())
        observable = np.concatenate(observable_parts, axis=0).mean(axis=0)

        predicted = predict_cells(model, sample, condition, data.pert_index,
                                  device, data.naming, chunk=chunk)
        gene_hat = predicted.mean(axis=0)
        gene_true, control_mean = stats.mean[condition], stats.control
        # The residual the additive component leaves. L2(additive) = ||this||
        # identically, so it is not a diagnostic quantity but the error itself.
        residual_true = gene_true - control_mean - additive

        if genes is not None:
            gene_hat, gene_true = gene_hat[genes], gene_true[genes]
            control_mean = control_mean[genes]
            additive, residual, residual_true = (additive[genes], residual[genes],
                                                 residual_true[genes])

        rows.append({
            "condition": condition,
            "n_true": int(stats.n[condition]),
            # Gene space: what every reported metric is computed on.
            "gene_ratio": _ratio(gene_hat - control_mean, gene_true - control_mean),
            "gene_cos": _cosine(gene_hat - control_mean, gene_true - control_mean),
            "l2": float(np.linalg.norm(gene_hat - gene_true)),
            # The split. `residual_share` is the learned term's size against the
            # closed-form one, so a run with share ~0 has learned nothing regardless of
            # what its l2 says.
            "additive_norm": float(np.linalg.norm(additive)),
            "residual_norm": float(np.linalg.norm(residual)),
            "residual_share": _ratio(residual, additive),
            "residual_cos": _cosine(residual, residual_true),
            "residual_ratio": _ratio(residual, residual_true),
            # Observable space: the coordinates the operator actually acts in, so a gap
            # between this and residual_cos localises the loss to the readout.
            "observable_norm": float(np.linalg.norm(observable)),
            # The scale the per-condition calibration chose, so a scored run records what
            # was applied instead of leaving it to be inferred from the config.
            "residual_scale": float(scale),
        })
    return rows
