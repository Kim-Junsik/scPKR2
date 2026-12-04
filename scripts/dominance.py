"""What the dominance gate learned (model.generator_dominance, src/models/generator.py).

    python scripts/dominance.py results/runs/v0_dom_t3v0_s*
    python scripts/dominance.py results/runs/v0_dom_t1v_s0 --top 20

Per run: the shared delta (Norman's sub-additivity, if it is there), each perturbation's
own m with its name, and the weights w_a the gate gives the members of every combination
the run trained on and every one it is scored on. A combination reads 'A 1.00 / B 0.03'
when A switches B off. The mechanism is working where a training combination that is one
member alone (Panobinostat + Alvespimycin on ComboSciPlex) reads as that member at 1 and
the other near 0.

CPU only, nothing written. A folder that is a seed ensemble is read member by member.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.data.dataset import condition_genes  # noqa: E402
from src.eval.diagnostics import load_run  # noqa: E402
from src.eval.ensemble import is_ensemble, members_of  # noqa: E402


def combination_lines(response, conditions, data) -> list[str]:
    names = {i: n for n, i in data.pert_index.items()}
    lines = []
    for condition in conditions:
        genes = condition_genes(condition, data.naming)
        if len(genes) < 2 or any(g not in data.pert_index for g in genes):
            continue
        ordered = sorted(data.pert_index[g] for g in genes)
        weights = response.composition_weights(ordered)
        lines.append("    " + " / ".join(f"{names[p]} {float(w):.2f}"
                                         for p, w in zip(ordered, weights)))
    return lines


def report(run: str, top: int) -> None:
    config, data, _, fold, model = load_run(run, "cpu")
    response = model.modulation
    print(f"=== {os.path.basename(run)} ===")
    if getattr(response, "dominance", None) is None:
        print("  no dominance gate (model.generator_dominance is off)")
        return
    m = response.dominance.detach().cpu()
    delta = float(response.dominance_shared.detach())
    low, high = response.DOMINANCE_RANGE
    print(f"  delta {delta:+.3f}   (a pair whose members have no m of their own keeps "
          f"exp(-delta) = {math.exp(-min(max(delta, low), high)):.3f} of each)")
    names = {i: n for n, i in data.pert_index.items()}
    order = sorted(range(m.numel()), key=lambda i: -abs(float(m[i])))
    shown = [i for i in order if float(m[i]) != 0.0][:top]
    print(f"  m, largest first ({len(shown)} of {sum(float(v) != 0 for v in m)} non-zero):")
    for i in shown:
        print(f"    {names.get(i, i):<24} {float(m[i]):+.3f}")
    print("  trained on:")
    print("\n".join(combination_lines(response, fold["train"], data)) or "    (no combination)")
    print("  scored on:")
    print("\n".join(combination_lines(response, fold["test"], data)) or "    (no combination)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--top", type=int, default=12, help="how many m to list per run")
    args = parser.parse_args()
    runs = sorted({os.path.abspath(r) for pattern in args.runs
                   for r in (glob.glob(pattern) or [pattern])})
    os.chdir(ROOT)  # the runs' configs name their split files relative to the repo root
    for run in runs:
        for member in (members_of(run) if is_ensemble(run) else [run]):
            report(member, args.top)


if __name__ == "__main__":
    main()
