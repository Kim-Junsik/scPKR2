"""Arms side by side, each the mean of its runs, scored the way the main tables are.

    python scripts/arm_table.py --group double --device cuda base='results/runs/nEp0fm_f3_s*' P='results/runs/nEp0fmP_f3_s*' D='results/runs/nEp0fmD_f3_s*' PD='results/runs/nEp0fmPD_f3_s*'
    python scripts/arm_table.py --group all --device cuda base='results/runs/cDfm_s[012]' P='results/runs/cDfmP_s*' D='results/runs/cDfmD_s*' PD='results/runs/cDfmPD_s*'
    python scripts/arm_table.py --group single --group-export --device cuda base='results/runs/nEp0fm_comb_f3_s*' SE='results/runs/nEp0fmSE_comb_f3_s*'

--group-export reads the block's own export (run_celleval.py --group), which Table 2 needs:
DE-Spearman and DS are computed over every perturbation in the scored file, so the singles
and doubles of a combinations fold are exported and scored apart.

The main-table rule, per run:
- L2 over the 1,000 scanpy-HVG genes, from N_p soft cells (scDFM eq. 15, --n-cells 0).
- MSE, MAE, Pearson delta and DS from celleval_soft_bounded_n128/ce0542.
- DE-Spearman from celleval_sample_bounded_n128/ce0542.

Produce both folders first (scripts/metric_arms.sh does it after each run), with
--profile full: cell-eval's default 'minimal' has no de_spearman_sig.

The first arm is the reference: every other arm's row is followed by its difference from
it, and the last column counts the columns it improves. A reading (the part after ':')
is compared with the first arm read the same way, so 'cx:1.2m' is set against
'base:1.2m' and never against plain 'base', whose rescaled columns it does not share. --per-run adds each run's row
under its arm; the seeds pair across arms. The scorer correction for the
published rows (MSE x1.042, DS +0.0126) is left out: it cancels in a difference.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_table import celleval_means, compute_l2  # noqa: E402
from run_celleval import celleval_dir  # noqa: E402

COLUMNS = [("L2", None, False), ("MSE", "mse", False), ("MAE", "mae", False),
           ("DE", "de_spearman_sig", True), ("PD", "pearson_delta", True),
           ("DS", "discrimination_score_l1", True)]


def reading(name: str) -> tuple[float | None, str, float | None, float | None]:
    """'V' -> (None, random); 'V:1.25' -> (1.25, random); 'V:m' -> (None, matched);
    'V:1.25m' -> (1.25, matched). The part after ':' names how the runs are read.
    A trailing '+cfB' or '+cfBaA' adds the closed-form blend (run_celleval.py
    --closed-form B [--closed-form-alpha A]): 'Vens:1.2m+cf0.75' -> (1.2, matched, 0.75,
    None). Returned as (effect, sources, closed_form, closed_form_alpha)."""
    _, _, spec = name.partition(":")
    spec, _, blend = spec.partition("+cf")
    sources = "matched" if spec.endswith("m") else "random"
    number = spec[:-1] if spec.endswith("m") else spec
    beta, _, alpha = blend.partition("a")
    return ((float(number) if number else None), sources,
            (float(beta) if beta else None), (float(alpha) if alpha else None))


def strip_cic(name: str) -> tuple[str, bool]:
    """'baseens:1.2m+cic' -> ('baseens:1.2m', True): '+cic' reads the DE column, the one
    read off the sample gate, from the changes-in-changes export (run_celleval.py --cic,
    src/eval/cic.py). The other five are soft-gate columns and do not change."""
    if name.endswith("+cic"):
        return name[:-len("+cic")], True
    return name, False


def score_run(run_dir: str, group: str, device: str, tag: str,
              group_export: bool = False, effect: float | None = None,
              cells: int | None = 128, sources: str = "random",
              closed_form: float | None = None,
              closed_form_alpha: float | None = None, cic: bool = False) -> dict[str, float]:
    block = group if group_export else None
    soft = os.path.join(celleval_dir("soft", None, True, cells, None, block, effect,
                                     sources, closed_form, closed_form_alpha), tag)
    sample = os.path.join(celleval_dir("sample", None, True, cells, None, block, effect,
                                       sources, closed_form, closed_form_alpha, cic), tag)
    soft_values = celleval_means(run_dir, "soft", group, None, True, soft) or {}
    sample_values = celleval_means(run_dir, "sample", group, None, True, sample) or {}
    row = {"L2": compute_l2(run_dir, device, 0, "soft", 1000, group, None, "beta", True,
                            effect, sources, closed_form, closed_form_alpha)}
    for name, key, _ in COLUMNS[1:]:
        source = sample_values if name == "DE" else soft_values
        row[name] = float(source[key]) if key in source else float("nan")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arms", nargs="+",
                        help="NAME='glob of run folders', or NAME:S='glob' to read those runs "
                             "under eval.effect_scale S (run_celleval.py --effect-scale S), "
                             "so a run and its rescaled reading sit side by side. A trailing "
                             "m (NAME:m, NAME:1.25m) reads the matched-source export "
                             "(run_celleval.py --sources matched), and '+cfB' after it the "
                             "closed-form blend B (NAME:1.2m+cf0.75; run_celleval.py "
                             "--closed-form). A final '+cic' reads DE from the "
                             "changes-in-changes export (run_celleval.py --cic)")
    parser.add_argument("--group", default="double", choices=["double", "single", "all"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--results-tag", default="ce0542")
    parser.add_argument("--group-export", action="store_true",
                        help="read the per-block export (run_celleval.py --group); Table 2")
    parser.add_argument("--pred-cells", type=int, default=128,
                        help="read the export with this many predicted cells per condition; 0 "
                             "= the condition's real count (val_queue.py --pred-cells 0)")
    parser.add_argument("--per-run", action="store_true",
                        help="also print each run's row under its arm (seeds pair across arms)")
    args = parser.parse_args()

    arms = []
    for spec in args.arms:
        name, _, pattern = spec.partition("=")
        base, cic = strip_cic(name)
        effect, sources, closed_form, closed_form_alpha = reading(base)
        # a finished run, or a seed ensemble of finished runs (src/eval/ensemble.py)
        runs = sorted(r for r in glob.glob(pattern.strip("'\""))
                      if os.path.exists(os.path.join(r, "checkpoint.pt"))
                      or os.path.exists(os.path.join(r, "ensemble.json")))
        if not runs:
            raise SystemExit(f"{name}: no finished run matches {pattern}")
        arms.append((name, runs, (effect, sources, closed_form, closed_form_alpha, cic)))

    means = {}
    for name, runs, (effect, sources, closed_form, closed_form_alpha, cic) in arms:
        rows = []
        for run in runs:
            row = score_run(run, args.group, args.device, args.results_tag,
                            args.group_export, effect, args.pred_cells or None, sources,
                            closed_form, closed_form_alpha, cic)
            missing = [c for c, v in row.items() if not np.isfinite(v)]
            if missing:
                hint = ("  (scored with --profile minimal? rescore it with --score-only "
                        "--profile full)" if missing == ["DE"] else "")
                print(f"  [warn] {os.path.basename(run)} has no {', '.join(missing)}{hint}")
            rows.append(row)
        # A column missing from any run is nan for the arm: a mean over fewer runs than
        # the arm's count would read as all of them.
        mean = {c: float(np.mean([r[c] for r in rows])) for c, _, _ in COLUMNS}
        means[name] = (mean, len(runs), list(zip(runs, rows)))

    def cells(values: dict, signed: bool = False) -> str:
        sign = "+" if signed else ""
        return " ".join(format(values[c], f"{sign}9.5f" if c in ("MSE", "MAE") else f"{sign}9.4f")
                        for c, _, _ in COLUMNS)

    width = max(8, *(len(name) for name, *_ in arms))
    header = f"{'arm':{width}s} {'runs':>4s} " + " ".join(f"{c:>9s}" for c, _, _ in COLUMNS)
    print(header + "   better")
    print("-" * (len(header) + 9))
    # The first arm under each reading (the part after ':') is that reading's reference.
    first: dict[str, str] = {}
    for name, *_ in arms:
        first.setdefault(name.partition(":")[2], name)
    for name, *_ in arms:
        values, count, per_run = means[name]
        print(f"{name:{width}s} {count:4d} " + cells(values))
        reference = means[first[name.partition(":")[2]]][0]
        if name != first[name.partition(":")[2]]:
            better = sum(1 for c, _, high in COLUMNS
                         if np.isfinite(values[c]) and np.isfinite(reference[c])
                         and values[c] != reference[c] and (values[c] > reference[c]) == high)
            difference = {c: values[c] - reference[c] for c, _, _ in COLUMNS}
            print(f"{'  diff':{width}s} {'':4s} " + cells(difference, signed=True)
                  + f"   {better}/6")
        if args.per_run:
            for run, row in per_run:
                # The part after the arm's prefix: s0, or f3_s0.
                label = "_".join(os.path.basename(run).split("_")[1:]) or os.path.basename(run)
                print(f"    {label:9s} " + cells(row))
    print("\nlower is better: L2, MSE, MAE.  higher is better: DE, PD (Pearson delta), DS.")


if __name__ == "__main__":
    main()
