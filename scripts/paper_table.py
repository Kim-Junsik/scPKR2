"""The reported metric table, joined from the two places its numbers live.

    python scripts/paper_table.py                    every s2_* run
    python scripts/paper_table.py --filter s2_pcab   one sweep
    python scripts/paper_table.py --no-l2            skip the checkpoint pass

Eight metrics are reported in the literature this is compared against. They do not
all come from one place, and two of them cannot be produced here at all:

  MSE, MAE, DE-Spearman, Pearson delta, DS   cell-eval, from celleval/agg_results.csv
  L2                                          not a cell-eval metric; computed here
  Pearson delta-hat, delta-hat-20             NOT COMPUTABLE under this protocol

The last two are printed as n/a rather than dropped, because a missing column in a
paper table reads as an oversight. Both are defined as a per-cell correlation of
residuals taken against x_train^(p), the centroid of perturbation p IN THE TRAINING
SET. This split holds out whole double perturbations, so no evaluated p appears in
training and that centroid does not exist; and prediction transports control cells,
so no cell-to-cell correspondence exists to correlate over either. Reporting them
would take a second evaluation under a within-perturbation cell split - a different
experiment, not a missing function.

L2 is eq. (15): mean over test perturbations of ||mu_hat_p - mu_p||_2, on the mean
vectors themselves rather than on the delta from control. It needs the model, so it
costs one transport pass per run; --no-l2 skips it.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eval.diagnostics import (condition_groups, load_run, measure_transport,
                                  scdfm_eval_genes)
# The export folder's name comes from the script that WRITES it, never rebuilt here.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_celleval import celleval_dir

# (column in agg_results.csv, header, higher-is-better). ASCII headers on purpose:
# a Korean Windows console is cp949 and mangles the arrows and greek the paper uses.
# DE_rho IS de_spearman_sig, NOT de_spearman_lfc_sig. The two sit side by side in
# cell-eval's output and measure different things: _sig is the rank correlation, across
# perturbations, of HOW MANY genes come out significantly changed; _lfc_sig is the rank
# correlation of the fold changes of those genes. This file read _lfc_sig from v2 on.
#
# Settled by reproducing the published Additive row, 128 predicted cells per
# perturbation as scDFM's test() does it:
#
#                        de_spearman_sig   de_spearman_lfc_sig
#   cell-eval 0.8.1          0.5550             0.6114
#   cell-eval 0.5.42         0.5543             0.6557
#   the paper's Additive     0.5564
#
# The published table says so itself once it is looked at: STATE has Pearson delta
# -0.0108 beside a DE-Spearman of 0.5288, which a fold-change correlation could not
# give, and Control is N.A., which is what a correlation of counts that are all zero is.
#
# IT IS ONE NUMBER PER SCORED FILE, repeated on every row, so averaging rows returns it
# and filtering rows does NOT restrict it - a block reported on its own has to be
# exported on its own (run_celleval.py --group).
CELLEVAL = [
    ("mse", "MSE", False),
    ("mae", "MAE", False),
    ("de_spearman_sig", "DE_rho", True),
    ("pearson_delta", "Pearson_d", True),
    ("discrimination_score_l1", "DS", True),
]
NOT_COMPUTABLE = ["Pears_dhat", "Pears_dhat20"]


def celleval_means(run_dir: str, gate: str | None = None,
                   group: str = "double",
                   calibration: str | None = None,
                   bounded: bool = False,
                   folder: str | None = None) -> dict[str, str] | None:
    """Reads the scoring produced under the SAME gate the L2 pass will use.

    run_celleval.py writes to celleval_<gate>[_a<alpha>]/, and the name is built by
    ITS OWN celleval_dir, imported here rather than rebuilt - so mixing a soft L2
    with a sample cell-eval, or a corrected L2 with uncorrected columns (five of the
    eight silently coming from different predictions), is not expressible.

    Averaged from the per-condition results.csv rather than read off
    agg_results.csv, because the aggregate cannot be split. Under the
    combination holdout celleval.build_pair scores everything in fold["test"],
    and that is 15 doubles AND the ~23 singles of the held-out genes; the
    literature reports those as two blocks. Taking the aggregate would have
    compared our mixed number against their Double column, with the easier
    singles making up the majority of our rows.

    The two agree exactly when nothing is filtered: checked on an additive run,
    all five metrics identical to 1e-16.
    """
    path = os.path.join(run_dir, folder or celleval_dir(gate, calibration, bounded),
                        "results.csv")
    if not os.path.exists(path):
        return None
    # celleval labels a double 'A+B' and a single 'A' (celleval.to_celleval_label),
    # so the separator is the arity.
    keep = {"double": lambda p: "+" in p,
            "single": lambda p: "+" not in p,
            "all": lambda p: True}[group]
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if keep(r.get("perturbation", ""))]
    if not rows:
        return None
    means: dict[str, str] = {}
    for key, _, _ in CELLEVAL:
        values = []
        for row in rows:
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
        if values:
            means[key] = str(float(np.mean(values)))
    means["n"] = str(len(rows))
    return means


def compute_l2(run_dir: str, device: str, n_cells: int, gate: str | None = None,
               infer_top_gene: int | None = None, group: str = "double",
               calibration: str | None = None,
               realisation: str = "beta", bounded: bool = False,
               effect_scale: float | None = None, sources: str | None = None,
               closed_form: float | None = None,
               closed_form_alpha: float | None = None) -> float:
    """Eq. (15) over the fold's test doubles - the same conditions resid_R2 uses.

    `infer_top_gene` restricts the gene space to the subset scDFM scores on, which
    is the only way the L2 columns compare: theirs is 1,000 scanpy-HVG genes of
    the test subset, ours is every gene in the cache.
    """
    overrides = {}
    if calibration:
        c, _, p = calibration.partition(",")
        overrides = {"residual_coefficient": float(c), "residual_power": float(p)}
    if gate == "sample":
        # Matched to what run_celleval.py exported with, so the L2 in a row and the
        # cell-eval columns beside it come from the same prediction.
        overrides["realisation"] = realisation
    if bounded:
        overrides["bound_mean"] = True
    if effect_scale is not None:
        # The same eval.effect_scale run_celleval.py --effect-scale exported with.
        overrides["effect_scale"] = float(effect_scale)
    if sources and sources != "random":
        # The same eval.source_cells run_celleval.py --sources exported with.
        overrides["source_cells"] = sources
    if closed_form:
        # The same eval.closed_form run_celleval.py --closed-form exported with.
        overrides["closed_form"] = float(closed_form)
        if closed_form_alpha is not None:
            overrides["closed_form_alpha"] = float(closed_form_alpha)
    config, data, stats, fold, model = load_run(run_dir, device, gate,
                                                eval_overrides=overrides)
    rng = np.random.default_rng(config["eval"]["seed"])
    conditions = condition_groups(data, stats, fold, config["split"]["method"])
    genes = scdfm_eval_genes(data, fold, infer_top_gene) if infer_top_gene else None
    wanted = {"double": conditions["test doubles"],
              "single": conditions["test singles"],
              "all": conditions["test doubles"] + conditions["test singles"]}[group]
    rows = measure_transport(model, data, stats, wanted, config, rng, device,
                             n_cells, genes=genes)
    return float(np.mean([r["l2"] for r in rows])) if rows else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", default=None)
    parser.add_argument("--filter", default=None)
    parser.add_argument("--no-l2", action="store_true", help="skip the model pass")
    parser.add_argument("--device", default="cpu",
                        help="the L2 pass transports cells; cpu is the default because "
                             "the usual reason to run this is that a sweep holds the gpu")
    parser.add_argument("--n-cells", type=int, default=256,
                        help="control cells transported per condition. 0 = as many as "
                             "the condition has real cells (N_p, scDFM eq. 15)")
    parser.add_argument("--infer-top-gene", type=int, default=None,
                        help="score L2 on scanpy-HVG genes of the test subset, as "
                             "scDFM does (their run.sh uses 1000)")
    parser.add_argument("--l2-gate", default=None,
                        choices=["soft", "hard", "sample"],
                        help="the gate for the L2 column alone; defaults to --gate. "
                             "THE REPORTING CONVENTION IS --gate sample --l2-gate soft: "
                             "L2 is a distance between population means, so it is read "
                             "from the mean the model states, and the five cell-eval "
                             "columns are read from cells drawn from it. With the mean "
                             "bounded the two L2s differ by 0.002 on norman additive, "
                             "so the choice does not move the column.")
    parser.add_argument("--gate", default=None,
                        choices=["soft", "hard", "sample"],
                        help="score under this hurdle gate instead of the one in "
                             "the checkpoint. L2 is recomputed with it and the "
                             "cell-eval columns are read from celleval_<gate>/, "
                             "so all six columns come from one point estimate. "
                             "Produce that folder first: "
                             "run_celleval.py <run> --gate <gate> --profile full")
    parser.add_argument("--mean", action="store_true",
                        help="add a row averaging every run listed, with the "
                             "per-column standard deviation underneath. This is "
                             "the number to report: the cited baselines are means "
                             "over the same five folds.")
    parser.add_argument("--group", default="double",
                        choices=["double", "single", "all"],
                        help="which held-out conditions to score. The additive "
                             "split holds out only doubles, so this changes "
                             "nothing there. The combination holdout also holds "
                             "out the singles of every held-out gene, and the "
                             "literature reports Single and Double as separate "
                             "blocks - run this twice to fill both.")
    parser.add_argument("--realisation", default="beta",
                        choices=["beta", "gamma", "clamped_gaussian"],
                        help="must match what run_celleval.py exported with, and the "
                             "default is kept equal to that script's so the two cannot "
                             "silently disagree - they did once, and a change that did "
                             "nothing looked like a change that did not work")
    parser.add_argument("--pred-cells", type=int, default=None,
                        help="read the export made with run_celleval.py --pred-cells")
    parser.add_argument("--group-export", action="store_true",
                        help="the export was made per block with run_celleval.py "
                             "--group, so read that block's own folder. Needed for "
                             "DE_rho and DS whenever a split holds out singles and "
                             "doubles together: both are computed over every "
                             "perturbation in the scored file, so filtering rows "
                             "afterwards does not separate them.")
    parser.add_argument("--results-tag", default=None,
                        help="read the scores written with run_celleval.py --results-tag")
    parser.add_argument("--baseline", default=None, choices=["control", "additive"],
                        help="read the cell-eval columns of a reference export made by "
                             "run_celleval.py --baseline; use with --no-l2")
    parser.add_argument("--bound-mean", action="store_true",
                        help="must match what run_celleval.py exported with")
    parser.add_argument("--calibration", default=None, metavar="C,P",
                        help="the per-condition residual scale this table reports, "
                             "c,p for s = clip(c ||r||^-p, 0, s_max). It is applied to "
                             "the L2 pass AND used to pick the cell-eval export folder, "
                             "so the two halves of every row come from one reading of "
                             "the checkpoint. Must match what run_celleval.py was given: "
                             "a reader that disagrees with the writer reports 'no "
                             "cell-eval yet' for an export sitting on disk.")
    parser.add_argument("--csv", default=None, help="also write the table here")
    args = parser.parse_args()

    # A --filter widens the search to every run, then narrows by name. Filtering
    # the s2_* default instead made --filter useless for any other tag: the
    # candidate list never contained the run being asked for, and the script said
    # "no finished run matched" for a run sitting right there on disk.
    if args.runs:
        runs = args.runs
    elif args.filter:
        runs = [r for r in sorted(glob.glob("results/runs/*"))
                if args.filter in os.path.basename(r)]
    else:
        runs = sorted(glob.glob("results/runs/s2_*"))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "checkpoint.pt"))]
    if not runs:
        print("no finished run matched.")
        return

    l2_gate = args.l2_gate or args.gate
    print(f"scoring the {args.group} held-out conditions"
          + (f"  (L2 under {l2_gate}, cell-eval columns under {args.gate})"
             if l2_gate != args.gate else ""))
    headers = ["L2"] + [h for _, h, _ in CELLEVAL] + NOT_COMPUTABLE
    line = f"{'run':32s} " + " ".join(f"{h:>12s}" for h in headers)
    print(line)
    print("-" * len(line))

    table = []
    for run_dir in runs:
        name = os.path.basename(run_dir.rstrip("/\\"))
        folder = celleval_dir(args.gate, args.calibration, args.bound_mean,
                              args.pred_cells, args.baseline,
                              args.group if args.group_export else None)
        if args.results_tag:
            folder = os.path.join(folder, args.results_tag)
        values = celleval_means(run_dir, args.gate, args.group, args.calibration,
                                args.bound_mean, folder)
        l2 = (float("nan") if args.no_l2 else
              compute_l2(run_dir, args.device, args.n_cells, l2_gate,
                         args.infer_top_gene, args.group, args.calibration,
                         args.realisation, args.bound_mean))

        cells = [f"{l2:12.4f}" if np.isfinite(l2) else f"{'-':>12s}"]
        record = {"run": name, "L2": l2}
        for key, header, _ in CELLEVAL:
            raw = (values or {}).get(key)
            try:
                number = float(raw)
                cells.append(f"{number:12.4f}")
                record[header] = number
            except (TypeError, ValueError):
                # No agg_results.csv yet, or the metric was not in the profile that
                # was run. Distinguished from a real zero by the dash.
                cells.append(f"{'-':>12s}")
                record[header] = None
        cells += [f"{'n/a':>12s}" for _ in NOT_COMPUTABLE]
        print(f"{name[:31]:32s} " + " ".join(cells))
        table.append(record)

    print("\nlower is better: L2, MSE, MAE.  higher is better: DE_rho, Pearson_d, DS.")
    print("'-' means the run has no cell-eval score yet:"
          "\n  python scripts/run_celleval.py <run> --profile full")
    print("'n/a' means the metric is not defined under a combination-holdout split;"
          "\n  see this script's docstring for why.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["run", "L2"] +
                                    [h for _, h, _ in CELLEVAL])
            writer.writeheader()
            writer.writerows(table)
        print(f"\n-> {args.csv}")


if __name__ == "__main__":
    main()
