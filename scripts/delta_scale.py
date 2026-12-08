"""Size and direction of each predicted effect against the real one, and what resizing would do.

    python scripts/delta_scale.py t3v0 --ours v0_base --scdfm /mnt/data/dev/scDFM/result/v1
    python scripts/delta_scale.py t2v --block double --ours v0_base --scdfm /mnt/data/dev/scDFM/result/v1
    python scripts/delta_scale.py t3v0 t3v1 t3v2 --ours v0_base --sweep

Read from the exported cells the tables were scored on (the soft-gate export for ours,
the 128-cell prediction for scDFM). Per condition, with D = mean(real) - mean(real control)
and P = mean(pred) - mean(pred control) on the scored genes:

  |D|        size of the real effect
  size       |P| / |D|: 1 is the right size, below 1 too small, above too large
  cos        direction agreement of P with D (Pearson delta is close to this)
  s*         the factor on P that would minimise this condition's MSE, <P,D>/<P,P>
  DS         cell-eval 0.5.42's discrimination_score_l1, recomputed: |P| against every
             condition's |D| by L1 distance, leaving out a gene named exactly like the
             condition label (cell-eval's exclude_target_gene), score 1 - rank/N with rank
             0-based. The script checks its mean against the scored results.csv.
  nearest    the condition whose |D| the prediction is closer to, when it is not its own

The exclusion is by exact name, so it is not applied evenly: our export labels a single
'BAK1' and drops gene BAK1 - for a CRISPRa single the most changed gene - while scDFM's
'BAK1+control' matches no gene name (its files carry none) and keeps it. --keep-target
recomputes ours as scDFM's is scored. Doubles ('A+B') match no gene in either.

--sweep: every prediction's effect resized by s = a (|P| / m0)^b before MSE, DS and L2 are
recomputed from the means, where m0 is the median |P| over the families given (printed,
since a rule chosen here would carry it). b = 0 is one shared factor; b > 0 enlarges large
predicted effects more than small ones. The resized mean is c + s P clipped at 0, which is
what resizing every predicted cell's change from its control cell gives on average, up to
that clipping. PD (pearson delta) does not change under s. DE-Spearman needs the cells
themselves and is not estimated.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)  # src.eval.closed_form for --blend

from run_celleval import celleval_dir  # noqa: E402

BLOCKS = {"t1v": ["double"], "t2v": ["single", "double"],
          "t3v0": ["all"], "t3v1": ["all"], "t3v2": ["all"],
          # the TEST folds (scripts/test_queue.py): --ours is then an arm, base or X
          "t1": ["all"], "t2": ["single", "double"], "t3": ["all"]}
TEST = ("t1", "t2", "t3")
CONTROLS = ("control", "non-targeting", "ctrl")
GRID_A = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
GRID_B = [0.0, 0.25, 0.5, 0.75, 1.0]
KEEP_TARGET = False  # --keep-target: DS over every gene, as when no gene matches a label


def key(label: str) -> str:
    return "+".join(sorted(p for p in label.split("+") if p not in CONTROLS))


def bulk(path: str):
    """(control mean, {key: (raw label, mean)}, gene names)."""
    import anndata as ad

    adata = ad.read_h5ad(path)
    column = "target" if "target" in adata.obs else "perturbation"
    labels = adata.obs[column].astype(str).to_numpy()
    X = adata.X
    out, control = {}, None
    for label in np.unique(labels):
        mean = np.asarray(X[labels == label].mean(axis=0)).ravel().astype(np.float64)
        if label in CONTROLS:
            control = mean
        else:
            out[key(label)] = (label, mean)
    if control is None:
        raise SystemExit(f"{path}: no control cells")
    return control, out, np.asarray(adata.var_names).astype(str)


def load(pred_path: str, real_path: str) -> dict:
    c_real, real, genes = bulk(real_path)
    c_pred, pred, _ = bulk(pred_path)
    if set(pred) != set(real):
        raise SystemExit(f"{pred_path}: conditions differ from {real_path}")
    names = sorted(real)
    return {"names": names, "labels": [real[n][0] for n in names], "genes": genes,
            "c_pred": c_pred, "c_real": c_real,
            "Mp": np.stack([pred[n][1] for n in names]),
            "Mr": np.stack([real[n][1] for n in names])}


def evaluate(d: dict, scale: np.ndarray | None = None) -> dict:
    P = d["Mp"] - d["c_pred"]
    if scale is not None:
        P = np.maximum(d["c_pred"] + scale[:, None] * P, 0.0) - d["c_pred"]
    D = d["Mr"] - d["c_real"]
    Mp = d["c_pred"] + P
    eff_real, eff_pred = np.abs(D), np.abs(P)
    n = len(d["names"])
    rows = {}
    for i, name in enumerate(d["names"]):
        keep = (np.ones(len(d["genes"]), bool) if KEEP_TARGET
                else d["genes"] != d["labels"][i])
        distances = np.abs(eff_real[:, keep] - eff_pred[i, keep]).sum(axis=1)
        order = np.argsort(distances, kind="stable")
        rank = int(np.where(order == i)[0][0])
        nP, nD = np.linalg.norm(P[i]), np.linalg.norm(D[i])
        rows[name] = {
            "|D|": float(nD), "|P|": float(nP),
            "size": float(nP / max(nD, 1e-12)),
            "cos": float(P[i] @ D[i] / max(nP * nD, 1e-12)),
            "s*": float(P[i] @ D[i] / max(P[i] @ P[i], 1e-12)),
            "mse": float(np.mean((Mp[i] - d["Mr"][i]) ** 2)),
            "mae": float(np.mean(np.abs(Mp[i] - d["Mr"][i]))),
            # cell-eval's pearson_delta: the predicted against the real change from control;
            # 0 (no correlation) for a prediction with no change at all, where it is undefined
            "pd": pearson(P[i], D[i]),
            "l2": float(np.linalg.norm(Mp[i] - d["Mr"][i])),
            "DS": 1.0 - rank / n,
            "nearest": d["names"][order[0]] if rank > 0 else "",
        }
    return {"rows": rows,
            **{k: float(np.mean([r[k] for r in rows.values()]))
               for k in ("mse", "mae", "pd", "l2", "DS")}}


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def fold_of(run: str) -> str:
    """The run's fold: its tag without the seed (nEp0fm_f3_s1 -> nEp0fm_f3, cDfmP_s4 -> cDfmP)."""
    return re.sub(r"_s\d+$", "", run)


def ensemble(runs: list[tuple[dict, float]]) -> list[tuple[dict, float]]:
    """One member per fold: the seeds' predicted condition means averaged.

    With matched source cells every seed transports the same control cells, so this is
    exactly the mean of an ensemble that averages the seeds' per-cell predictions mu. The
    real side is averaged too (each export subsampled its own real cells). DS of the
    result is recomputed, so its cell-eval value is unknown (nan).
    """
    by_fold: dict[str, list[dict]] = {}
    for d, _ in runs:
        by_fold.setdefault(fold_of(d["run"]), []).append(d)
    out = []
    for fold, members in sorted(by_fold.items()):
        first = members[0]
        for d in members[1:]:
            if d["names"] != first["names"] or list(d["genes"]) != list(first["genes"]):
                raise SystemExit(f"{fold}: seeds disagree on conditions or scored genes")
        merged = {k: first[k] for k in ("names", "labels", "genes")}
        if "path" in first:
            merged["path"] = first["path"]  # a member's run folder: its config fixes the fold
        for k in ("Mp", "Mr", "c_pred", "c_real"):
            merged[k] = np.mean([d[k] for d in members], axis=0)
        merged["run"] = f"{fold} ({len(members)} seeds)"
        out.append((merged, float("nan")))
    return out


def compare_ensemble(family: str, singles: list[tuple[dict, float]],
                     ensembles: list[tuple[dict, float]]) -> None:
    metrics = ("l2", "mse", "mae", "pd", "DS")
    single = [evaluate(d) for d, _ in singles]
    ens = [evaluate(d) for d, _ in ensembles]
    print(f"\n=== {family}: {len(singles)} single runs vs {len(ens)} fold ensembles "
          f"(means; L2 from the 128 predicted cells, not N_p) ===")
    print("  " + f"{'':<30}" + "".join(f"{m:>10}" for m in ("L2(128)", "MSE", "MAE", "PD", "DS")))
    print("  " + f"{'single models (mean)':<30}"
          + "".join(f"{np.mean([e[m] for e in single]):>10.5f}" for m in metrics))
    print("  " + f"{'ensemble (mean over folds)':<30}"
          + "".join(f"{np.mean([e[m] for e in ens]):>10.5f}" for m in metrics))
    for (d, _), e in zip(ensembles, ens):
        print("  " + f"  {d['run']:<28}" + "".join(f"{e[m]:>10.5f}" for m in metrics))


def our_runs(prefix: str, family: str, block: str, tag: str,
             sources: str = "random", effect: float | None = None) -> list[tuple[dict, float]]:
    """(loaded export, the soft-gate DS mean cell-eval wrote) per seed. effect reads the
    export rescored under eval.effect_scale (run_celleval.py --effect-scale)."""
    if family in TEST:
        from test_queue import run_glob
        pattern = run_glob(family, prefix)
    else:
        pattern = f"results/runs/{prefix}_{family}_s*"
    runs = sorted(r for r in glob.glob(os.path.join(ROOT, pattern))
                  if os.path.exists(os.path.join(r, "checkpoint.pt")))
    if not runs:
        raise SystemExit(f"no runs {pattern}")
    folder = celleval_dir("soft", None, True, 128, None, block, effect, sources)
    out = []
    for run in runs:
        d = load(os.path.join(run, folder, "pred.h5ad"), os.path.join(run, folder, "real.h5ad"))
        d["run"] = os.path.basename(run)
        d["path"] = run
        out.append((d, scored_ds(os.path.join(run, folder, tag, "results.csv"))))
    return out


_CLOSED_FORM: dict[tuple, tuple] = {}


def closed_form_effects(d: dict, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """[conditions, scored genes] and [conditions] bool: src/eval/closed_form.EvidenceRidge
    fitted on the training conditions of d's run - its own cache, split and fold, read from
    its checkpoint, as load_run attaches it - and whether it knows every perturbation of the
    condition (where it does not, the blend keeps the model alone, as predict() does)."""
    import torch

    from src.data import splits
    from src.eval import baselines
    from src.eval.closed_form import fitted
    from src.eval.diagnostics import _dataset

    path = d["path"]
    if not os.path.exists(os.path.join(path, "checkpoint.pt")):
        from src.eval.ensemble import members_of  # an ensemble: its members share the split
        path = members_of(path)[0]
    config = torch.load(os.path.join(path, "checkpoint.pt"), map_location="cpu",
                        weights_only=False)["config"]
    method = config["split"]["method"]
    key = (config["data"]["cache_h5ad"], method, config["split"]["fold"],
           config["split"].get("source"), config["split"].get("validation_fold"), alpha)
    if key not in _CLOSED_FORM:
        data, stats = _dataset(config)
        fold = splits.folds(config, method)[config["split"]["fold"]]
        train = baselines.subsample_conditions(
            baselines.training_conditions(stats, fold, method), data.naming,
            float(config["split"].get("train_condition_fraction", 1.0)),
            int(config["split"].get("train_condition_seed", 0)))
        ridge = fitted(stats, train, alpha)
        by_key = {key_of: c for c in stats.mean for key_of in [key_fn(c)]}
        _CLOSED_FORM[key] = (ridge, by_key, {g: i for i, g in enumerate(data.gene_names)})
    ridge, by_key, gene_index = _CLOSED_FORM[key]
    columns = [gene_index[g] for g in d["genes"]]
    effects = np.stack([ridge.effect(by_key[name])[columns] for name in d["names"]])
    covered = np.array([ridge.covered(by_key[name]) for name in d["names"]])
    return effects, covered


def key_fn(condition: str) -> str:
    return key(condition)


def blend_sweep(groups: list[list[tuple[dict, float]]], betas: list[float],
                scales: list[float], alpha: float | None = None) -> None:
    """Every prediction becomes c + a [(1 - beta) P + beta C], clipped at 0: P the model's
    effect, C the closed-form one. beta = 0, a = 1 is the model as scored. A condition the
    ridge does not cover keeps beta = 0 (c + a P), as eval.closed_form does."""
    for runs in groups:
        for d, _ in runs:
            d["C"], d["covered"] = closed_form_effects(d, alpha)
    uncovered = sorted({n for runs in groups for d, _ in runs
                        for n, c in zip(d["names"], d["covered"]) if not c})
    print("\n=== blend with the closed-form evidence ridge: c + a [(1-beta) P + beta C] ===")
    if uncovered:
        print(f"  model alone (a perturbation in no training condition): {', '.join(uncovered)}")
    results = {}
    for beta in betas:
        for a in scales:
            per_family = []
            for runs in groups:
                scored = []
                for d, _ in runs:
                    P = d["Mp"] - d["c_pred"]
                    b = beta * d["covered"][:, None]
                    mixed = {**d, "Mp": np.maximum(d["c_pred"] + a * ((1 - b) * P
                                                                     + b * d["C"]), 0.0)}
                    scored.append(evaluate(mixed))
                per_family.append({k: np.mean([e[k] for e in scored])
                                   for k in ("mse", "mae", "pd", "l2", "DS")})
            results[(beta, a)] = {k: float(np.mean([f[k] for f in per_family]))
                                  for k in ("mse", "mae", "pd", "l2", "DS")}
    for metric, fmt in (("mse", "{:>9.5f}"), ("mae", "{:>9.5f}"), ("pd", "{:>9.4f}"),
                        ("DS", "{:>9.4f}"), ("l2", "{:>9.4f}")):
        print(f"\n  {metric} (rows beta, columns a)")
        print("  " + f"{'beta':>6}" + "".join(f"{a:>9.2f}" for a in scales))
        for beta in betas:
            print("  " + f"{beta:>6.2f}" + "".join(fmt.format(results[(beta, a)][metric])
                                                   for a in scales))


def scored_ds(path: str) -> float:
    if not os.path.exists(path):
        return float("nan")
    with open(path, newline="", encoding="utf-8") as handle:
        values = [float(r["discrimination_score_l1"]) for r in csv.DictReader(handle)
                  if r["perturbation"] not in CONTROLS]
    return float(np.mean(values))


def scdfm_run(result: str, family: str, block: str, iteration: str) -> tuple[dict, float, int]:
    found = glob.glob(os.path.join(result, family, "*", "iteration_*", "pred.h5ad"))
    by_iteration = {int(re.search(r"iteration_(\d+)", p).group(1)): os.path.dirname(p)
                    for p in found}
    if not by_iteration:
        raise SystemExit(f"no predictions under {os.path.join(result, family)}")
    chosen = max(by_iteration) if iteration == "last" else int(iteration)
    folder = by_iteration[chosen]
    scored = os.path.join(folder, f"scpkr2_{block}")
    if block != "all":
        folder = scored  # the block's subset files, written by score_scdfm.py
    d = load(os.path.join(folder, "pred.h5ad"), os.path.join(folder, "real.h5ad"))
    return d, scored_ds(os.path.join(scored, "results.csv")), chosen


def check(label: str, mine: float, scored: float) -> None:
    if np.isfinite(scored) and abs(mine - scored) > 1e-6 and not KEEP_TARGET:
        print(f"  WARNING {label}: DS recomputed {mine:.4f}, cell-eval wrote {scored:.4f} - "
              f"the sweep's DS is not cell-eval's")


def table(family: str, block: str, runs, theirs, chosen, prefix) -> None:
    ours = [evaluate(d) for d, _ in runs]
    for (d, scored), result in zip(runs, ours):
        check(f"{prefix} {family}", result["DS"], scored)
    t = evaluate(theirs[0])
    check(f"scDFM {family}", t["DS"], theirs[1])
    names = sorted(ours[0]["rows"], key=lambda n: -ours[0]["rows"][n]["|D|"])

    def avg(name: str, field: str) -> float:
        return float(np.mean([r["rows"][name][field] for r in ours]))

    width = max(len(n) for n in names) + 2
    print(f"\n=== {family} {block}: {prefix} ({len(ours)} seeds, mean) | scDFM iteration "
          f"{chosen} ===  (largest real effect first)")
    print(f"{'condition':<{width}}{'|D|':>7}{'size':>7}{'cos':>7}{'s*':>7}{'DS':>7}"
          f"  {'nearest (ours)':<22}|{'|D|':>7}{'size':>7}{'cos':>7}{'s*':>7}{'DS':>7}")
    for name in names:
        nearest = Counter(r["rows"][name]["nearest"] for r in ours if r["rows"][name]["nearest"])
        near = nearest.most_common(1)[0][0] if nearest else ""
        r = t["rows"][name]
        print(f"{name:<{width}}{avg(name, '|D|'):>7.3f}{avg(name, 'size'):>7.2f}"
              f"{avg(name, 'cos'):>7.2f}{avg(name, 's*'):>7.2f}{avg(name, 'DS'):>7.3f}"
              f"  {near[:22]:<22}|{r['|D|']:>7.3f}{r['size']:>7.2f}{r['cos']:>7.2f}"
              f"{r['s*']:>7.2f}{r['DS']:>7.3f}")
    print(f"\n  ours : MSE {np.mean([o['mse'] for o in ours]):.5f}  DS "
          f"{np.mean([o['DS'] for o in ours]):.4f}")
    print(f"  scDFM: MSE {t['mse']:.5f}  DS {t['DS']:.4f}")


def ours_table(family: str, block: str, runs: list[tuple[dict, float]], prefix: str) -> None:
    """Per fold, per condition: our seeds' mean, with no scDFM prediction to set beside it
    (the official test folds have only scDFM's published means). Largest real effect first.

    Where a condition's DS is lost, `nearest` names the condition the prediction lands on,
    and size / cos say whether it is too small or pointing the wrong way.
    """
    by_fold: dict[str, list[dict]] = {}
    for d, _ in runs:
        by_fold.setdefault(fold_of(d["run"]), []).append(evaluate(d))
    fields = ("|D|", "size", "cos", "s*", "mse", "pd", "DS")
    for fold, seeds in sorted(by_fold.items()):
        names = sorted(seeds[0]["rows"], key=lambda n: -seeds[0]["rows"][n]["|D|"])
        width = max(len(n) for n in names) + 2
        print(f"\n=== {family} {block}: {fold} ({len(seeds)} seeds, mean) ===  "
              f"(largest real effect first)")
        print(f"{'condition':<{width}}" + "".join(f"{f:>8}" for f in fields) + "  nearest")
        for name in names:
            values = [np.mean([s["rows"][name][f] for s in seeds]) for f in fields]
            nearest = Counter(s["rows"][name]["nearest"] for s in seeds
                              if s["rows"][name]["nearest"])
            near = f"{nearest.most_common(1)[0][0]} ({sum(nearest.values())}/{len(seeds)})" \
                if nearest else ""
            print(f"{name:<{width}}" + "".join(f"{v:>8.3f}" if f != "mse" else f"{v:>8.5f}"
                                               for f, v in zip(fields, values)) + f"  {near}")
        print(f"  fold mean: MSE {np.mean([s['mse'] for s in seeds]):.5f}  PD "
              f"{np.mean([s['pd'] for s in seeds]):.4f}  DS {np.mean([s['DS'] for s in seeds]):.4f}")


def sweep(groups: list[list[tuple[dict, float]]], theirs: list[dict], prefix: str) -> None:
    """groups: one list of seeds per family. Metrics are averaged over seeds, then families."""
    norms = [np.linalg.norm(d["Mp"] - d["c_pred"], axis=1) for runs in groups for d, _ in runs]
    m0 = float(np.median(np.concatenate(norms)))
    print(f"\n=== sweep, {prefix}: s = a (|P| / m0)^b with m0 = {m0:.4f} ===")
    results = {}
    for b in GRID_B:
        for a in GRID_A:
            per_family = []
            for runs in groups:
                seeds = []
                for d, _ in runs:
                    norm = np.linalg.norm(d["Mp"] - d["c_pred"], axis=1)
                    s = np.clip(a * (norm / m0) ** b, 0.25, 4.0)
                    seeds.append(evaluate(d, s))
                per_family.append({k: np.mean([e[k] for e in seeds]) for k in ("mse", "l2", "DS")})
            results[(a, b)] = {k: float(np.mean([f[k] for f in per_family]))
                               for k in ("mse", "l2", "DS")}
    for metric, fmt in (("mse", "{:>9.5f}"), ("DS", "{:>9.4f}"), ("l2", "{:>9.4f}")):
        print(f"\n  {metric} (rows b, columns a; a=1 b=0 is the model as scored)")
        print("  " + f"{'b':>6}" + "".join(f"{a:>9.2f}" for a in GRID_A))
        for b in GRID_B:
            print("  " + f"{b:>6.2f}" + "".join(fmt.format(results[(a, b)][metric])
                                                for a in GRID_A))
    if theirs:
        t = [evaluate(d) for d in theirs]
        print(f"\n  scDFM (as scored, same families): mse {np.mean([e['mse'] for e in t]):.5f}"
              f"  DS {np.mean([e['DS'] for e in t]):.4f}  l2(128 cells) "
              f"{np.mean([e['l2'] for e in t]):.4f}")
        # The fair comparison of a factor: the same one on scDFM's own predictions (its
        # effect from its own control, resized by evaluate() exactly as ours is).
        print("\n  scDFM resized the same way (one shared factor a, b = 0)")
        print("  " + f"{'':>6}" + "".join(f"{a:>9.2f}" for a in GRID_A))
        per_a = [[evaluate(d, np.full(len(d["names"]), a)) for d in theirs] for a in GRID_A]
        for metric, fmt in (("mse", "{:>9.5f}"), ("DS", "{:>9.4f}"), ("l2", "{:>9.4f}")):
            print(f"  {metric:>6}" + "".join(fmt.format(np.mean([e[metric] for e in es]))
                                             for es in per_a))


def main() -> None:
    global KEEP_TARGET, GRID_A, GRID_B
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("families", nargs="+", choices=list(BLOCKS))
    parser.add_argument("--block", default=None)
    parser.add_argument("--ours", required=True,
                        help="a val_queue.py arm, <name>_<arm>; on t1 t2 t3 a test_queue.py "
                             "arm, base or X")
    parser.add_argument("--scdfm", default=None, help="result dir of a scdfm_queue.py run")
    parser.add_argument("--iteration", default="last")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--results-tag", default="ce0542")
    parser.add_argument("--keep-target", action="store_true",
                        help="DS without cell-eval's target-gene exclusion. It drops a gene "
                             "named like the label: our single 'BAK1' loses gene BAK1, "
                             "scDFM's 'BAK1+control' matches no gene and keeps it")
    parser.add_argument("--a", nargs="+", type=float, default=None,
                        help=f"the sweep's a values (default {GRID_A})")
    parser.add_argument("--b", nargs="+", type=float, default=None,
                        help=f"the sweep's b values (default {GRID_B}); --b 0 is one "
                             "shared factor, the form eval.effect_scale implements")
    parser.add_argument("--sources", default="random", choices=["random", "matched"],
                        help="read our matched-source export (run_celleval.py --sources matched)")
    parser.add_argument("--blend", nargs="*", type=float, default=None, metavar="BETA",
                        help="mix every prediction with the closed-form evidence ridge "
                             "(src/eval/closed_form.py) at these betas, for each --a scale "
                             "(default betas 0 0.25 0.5 0.75 1)")
    parser.add_argument("--blend-alpha", type=float, default=None, metavar="A",
                        help="the closed form's ridge strength (default: leave-one-condition-"
                             "out over the training conditions, as eval.closed_form_alpha)")
    parser.add_argument("--ensemble", action="store_true",
                        help="average each fold's seeds into one prediction (exact for "
                             "--sources matched): prints single runs against the fold "
                             "ensembles, and --sweep then resizes the ensembles")
    args = parser.parse_args()
    # A run's config names its cache and split files relative to the repo root (--blend
    # reads them), so work from there whatever directory this was started in.
    if args.scdfm:
        args.scdfm = os.path.abspath(args.scdfm)
    os.chdir(ROOT)
    KEEP_TARGET = args.keep_target
    GRID_A = args.a or GRID_A
    GRID_B = args.b or GRID_B

    groups, theirs = [], []
    for family in args.families:
        block = args.block or BLOCKS[family][0]
        if block not in BLOCKS[family]:
            parser.error(f"{family} has blocks {BLOCKS[family]}")
        runs = our_runs(args.ours, family, block, args.results_tag, args.sources)
        if args.ensemble:
            if args.sources != "matched":
                print("  NOTE: random sources - seeds transported different control cells, so "
                      "the averaged means are an approximation of a cell-level ensemble")
            fold_runs = ensemble(runs)
            compare_ensemble(f"{family} {block}", runs, fold_runs)
            groups.append(fold_runs)
            continue
        groups.append(runs)
        if args.blend is not None:
            continue
        if args.scdfm:
            d, scored, chosen = scdfm_run(args.scdfm, family, block, args.iteration)
            theirs.append(d)
            if not args.sweep:
                table(family, block, runs, (d, scored), chosen, args.ours)
        elif not args.sweep:
            ours_table(family, block, runs, args.ours)
    if args.blend is not None:
        blend_sweep(groups, args.blend or [0.0, 0.25, 0.5, 0.75, 1.0], args.a or [1.0],
                    args.blend_alpha)
        return
    if args.sweep:
        for runs, family in zip(groups, args.families):
            for d, scored in runs:
                check(f"{args.ours} {family}", evaluate(d)["DS"], scored)
        sweep(groups, theirs, args.ours)


if __name__ == "__main__":
    main()
