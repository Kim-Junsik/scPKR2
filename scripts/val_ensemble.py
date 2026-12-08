"""Validation read the way the tables are read: as seed ensembles.

    python scripts/val_ensemble.py t1v --arms v0_cxd v0_cxd5 v0_bd --effect-scale 1.2 --sources matched
    python scripts/val_ensemble.py t2v --block single --arms v0_base v0_cx --effect-scale 1.2 --sources matched
    python scripts/val_ensemble.py t3v0 t3v1 t3v2 --arms v0_base v0_F --sources matched

The tables report 3-member seed ensembles (scripts/ensemble_queue.py); the validation
queues and their compare.sh read single runs. An arm ranking from single runs need not
survive the averaging: an arm whose seeds disagree gains more from it than one whose
seeds agree. The T1 pick of 2026-12-07 (dom at x1.3) won on single runs and lost DS on
all five test folds as an ensemble.

For every arm and family, each subset of --members seeds of the arm's runs (the 10
triples of 5 seeds) is averaged into one prediction and scored, and the row is the mean
over the subsets, then over the families given. members 1 is the single-run mean that
compare.sh prints. With --sources matched every seed transports the same control cells
and every member's soft export already carries its effect scale and clip, so averaging
the exports is exactly the soft mean of the ensemble src/eval/ensemble.py builds; the
real side is averaged too (each export holds its own real cells).

Columns are scripts/delta_scale.py's: MSE, MAE, Pearson delta and DS as cell-eval
0.5.42 computes them on the soft export (DS recomputed; checked against cell-eval's
value for every single run), L2 over the export's genes from the 128 predicted cells,
not the tables' N_p L2, so compare it between arms only. DE needs the cells and is not
estimated: read it from compare.sh. 'DS range' is the lowest and highest DS over the
subsets, so a margin can be set against how much the choice of seeds moves it.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import delta_scale  # noqa: E402
from delta_scale import BLOCKS, check, evaluate, our_runs  # noqa: E402

METRICS = (("L2(128)", "l2", False), ("MSE", "mse", False), ("MAE", "mae", False),
           ("PD", "pd", True), ("DS", "DS", True))


def average(members: list[dict]) -> dict:
    """One prediction from several seeds of the same family (delta_scale.ensemble, for any
    subset rather than a whole fold)."""
    first = members[0]
    for d in members[1:]:
        if d["names"] != first["names"] or list(d["genes"]) != list(first["genes"]):
            raise SystemExit(f"{d['run']}: conditions or scored genes differ from {first['run']}")
    merged = {k: first[k] for k in ("names", "labels", "genes")}
    for k in ("Mp", "Mr", "c_pred", "c_real"):
        merged[k] = np.mean([d[k] for d in members], axis=0)
    return merged


def subsets_score(runs: list[dict], k: int) -> list[dict]:
    """Every k-subset of the runs averaged and scored."""
    if k > len(runs):
        return []
    return [evaluate(average(list(group))) for group in itertools.combinations(runs, k)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("families", nargs="+",
                        choices=[f for f in BLOCKS if f not in delta_scale.TEST])
    parser.add_argument("--block", default=None, help="t2v: single or double")
    parser.add_argument("--arms", nargs="+", required=True,
                        help="val_queue.py run prefixes, <name>_<arm> (v0_cxd); the first is "
                             "the reference")
    parser.add_argument("--members", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--effect-scale", type=float, default=None,
                        help="read the export rescored under this effect scale (Norman 1.2)")
    parser.add_argument("--sources", default="matched", choices=["random", "matched"])
    parser.add_argument("--results-tag", default="ce0542")
    args = parser.parse_args()
    if args.sources != "matched":
        print("  NOTE: random sources - seeds transported different control cells, so the "
              "averaged means approximate a cell-level ensemble")
    effect = args.effect_scale if args.effect_scale not in (None, 1.0) else None

    table: dict[tuple[str, int], dict] = {}
    for arm in args.arms:
        per_family: dict[int, list[dict]] = {k: [] for k in args.members}
        for family in args.families:
            block = args.block or BLOCKS[family][0]
            if block not in BLOCKS[family]:
                parser.error(f"{family} has blocks {BLOCKS[family]}")
            loaded = our_runs(arm, family, block, args.results_tag, args.sources, effect)
            for d, scored in loaded:
                check(f"{d['run']}", evaluate(d)["DS"], scored)
            runs = [d for d, _ in loaded]
            for k in args.members:
                scores = subsets_score(runs, k)
                if scores:
                    per_family[k].append({
                        **{key: float(np.mean([s[key] for s in scores])) for _, key, _ in METRICS},
                        "lo": float(min(s["DS"] for s in scores)),
                        "hi": float(max(s["DS"] for s in scores)),
                        "n": len(scores), "seeds": len(runs)})
        for k, families in per_family.items():
            if len(families) == len(args.families):  # every family has k seeds
                table[(arm, k)] = {
                    **{key: float(np.mean([f[key] for f in families])) for _, key, _ in METRICS},
                    "lo": float(np.mean([f["lo"] for f in families])),
                    "hi": float(np.mean([f["hi"] for f in families])),
                    "n": families[0]["n"], "seeds": min(f["seeds"] for f in families)}

    scale = f"x{args.effect_scale:g}" if args.effect_scale else "x1"
    block = args.block or BLOCKS[args.families[0]][0]
    print(f"\n=== {' '.join(args.families)} {block}, {scale}, {args.sources} sources: "
          f"seed ensembles, mean over every subset of the arm's seeds ===")
    width = max(len(a) for a in args.arms) + 2
    header = (f"{'arm':<{width}}{'members':>8}{'sets':>6}"
              + "".join(f"{m:>10}" for m, _, _ in METRICS) + f"{'DS range':>17}   better")
    print(header)
    print("-" * len(header))

    def cells(values: dict, signed: bool = False) -> str:
        sign = "+" if signed else ""
        return "".join(format(values[key], f"{sign}10.5f" if key in ("mse", "mae")
                              else f"{sign}10.4f") for _, key, _ in METRICS)

    reference = args.arms[0]
    for k in args.members:
        for arm in args.arms:
            if (arm, k) not in table:
                continue
            row = table[(arm, k)]
            print(f"{arm:<{width}}{k:>8}{row['n']:>6}" + cells(row)
                  + f"   {row['lo']:.4f}-{row['hi']:.4f}")
            if arm != reference and (reference, k) in table:
                ref = table[(reference, k)]
                diff = {key: row[key] - ref[key] for _, key, _ in METRICS}
                better = sum(1 for _, key, high in METRICS
                             if row[key] != ref[key] and (row[key] > ref[key]) == high)
                print(f"{'  diff':<{width}}{'':>8}{'':>6}" + cells(diff, signed=True)
                      + f"{'':>20}{better}/5")
        print()
    print("lower is better: L2, MSE, MAE.  higher is better: PD, DS.  DE: read compare.sh "
          "(single runs, CiC).")


if __name__ == "__main__":
    delta_scale.KEEP_TARGET = False
    main()
