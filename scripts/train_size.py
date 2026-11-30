"""Where a trained model makes an effect too small: on what it trained on, or only on new pairs.

    python scripts/train_size.py t1v t2v --ours v0_base --device cuda

Read-only: no training, no export, no score is written. Validation splits only. Real cells
are read for the training conditions and the validation conditions; a condition in the
fold's `excluded` list (the real test) is never read, and asking for one is an error.

WHY. On t1v the held-out doubles are predicted at about 0.86 of the additive size, and DS
falls with size. Two causes need different fixes, and the scores cannot tell them apart:

  A   the model is already too small on the doubles it TRAINED on -> the loss must ask for
      the right size
  B   it fits those, and only unseen pairs come out small -> the composition, not the fit

MEASURED, per condition, soft gate, bounded mean, scDFM's scored genes:

  P        mean over control cells of (prediction - the cell itself): no control noise
  D        mean(real) - mean(control)
  |D|^2    corrected for sampling: ||D||^2 - tr(S_real)/n_real - tr(S_ctrl)/n_ctrl. Without
           it a condition with few cells looks larger than it is and every prediction of it
           too small. A condition whose ||D||^2 is under twice that noise is left out.
  size     |P| / |D|                     1 = right, below 1 = too small
  cos      <P, D> / (|P| |D|)            direction
  s*       <P, D> / |P|^2                the factor on P that minimises MSE

Pooled over a group (sums over conditions, then the ratio), so strong effects weigh more.
"strong" is the part of a group at least as strong as the median held-out double, so the
training doubles are compared with the held-out ones at the same effect size. On training
conditions P was fitted to the same cells D comes from, so s* and cos there are slightly
flattering; size is not affected.

COMPOSITION, doubles whose two singles the model may be told about:
  P_ab/(P_a+P_b)   the model's double on the model's own two singles (least squares slope)
  real/add         the real double on the real singles' sum, noise-corrected
  ours/add         the model's double on the same real sum
real/add and ours/add need both real singles, so they cover fewer doubles on t2v, where a
validation single stands in for a held-out one and a single of the real test is not read.

VERDICT, fixed before any number was seen (2026-11-30), on t1v, strong doubles, mean over
seeds of the pooled size:
  training doubles < 0.90                          -> A
  training doubles >= 0.95 and held-out < 0.90     -> B
  anything else                                    -> undecided; no arm follows from it

CEILINGS, from the 128-cell exports the tables were scored on (as delta_scale.py reads
them): DS and MSE if every prediction kept its direction and only its size changed. They
use the validation answers, so they are bounds and never settings:
  one factor     the single factor that brings the pooled size to 1
  real size      each condition at its own real size
  best MSE       each condition at its own s*
A size fix cannot do better than "real size"; one that corrects only the average cannot do
better than "one factor".
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from delta_scale import BLOCKS, evaluate, our_runs  # noqa: E402
from src.eval.diagnostics import condition_groups, load_run, scdfm_eval_genes  # noqa: E402
from src.eval.predict import predict_cells  # noqa: E402

GROUPS = ("train singles", "train doubles", "test singles", "test doubles")
SHOWN = {"train singles": "train singles", "train doubles": "train doubles",
         "test singles": "held-out singles", "test doubles": "held-out doubles"}
A_BELOW, FITTED, B_BELOW = 0.90, 0.95, 0.90


def moments(cells: np.ndarray) -> tuple[np.ndarray, float]:
    """(mean, tr(Sigma)/n): the mean and the squared error it carries from sampling."""
    n = cells.shape[0]
    noise = float(cells.var(axis=0, ddof=1, dtype=np.float64).sum()) / n if n > 1 else np.inf
    return cells.mean(axis=0, dtype=np.float64), noise


def condition_row(P: np.ndarray, real: tuple, control: tuple) -> dict:
    D = real[0] - control[0]
    noise = real[1] + control[1]
    raw = float(D @ D)
    return {"P2": float(P @ P), "D2": raw - noise, "PD": float(P @ D),
            "usable": raw >= 2.0 * noise}


def pooled(rows: list[dict]) -> dict:
    """size, cos and s* of a group: sums over its conditions first, then the ratio."""
    if not rows:
        return {"n": 0, "size": np.nan, "median": np.nan, "cos": np.nan, "s*": np.nan}
    P2, D2, PD = (sum(r[k] for r in rows) for k in ("P2", "D2", "PD"))
    return {"n": len(rows), "size": float(np.sqrt(P2 / D2)),
            "median": float(np.median([np.sqrt(r["P2"] / r["D2"]) for r in rows])),
            "cos": float(PD / np.sqrt(P2 * D2)), "s*": float(PD / P2)}


def verdict(train: float, held: float) -> str:
    if not (np.isfinite(train) and np.isfinite(held)):
        return "undecided (a group is empty)"
    if train < A_BELOW:
        return f"A: too small already on the doubles it trained on ({train:.3f} < {A_BELOW})"
    if train >= FITTED and held < B_BELOW:
        return (f"B: training doubles fitted ({train:.3f} >= {FITTED}), held-out ones small "
                f"({held:.3f} < {B_BELOW})")
    return f"undecided (training {train:.3f}, held-out {held:.3f})"


@torch.no_grad()
def measure(run_dir: str, device: str, n_cells: int) -> dict:
    config, data, stats, fold, model = load_run(run_dir, device, "soft",
                                                eval_overrides={"bound_mean": True})
    groups = condition_groups(data, stats, fold, config["split"]["method"])
    genes = scdfm_eval_genes(data, fold, 1000)
    naming = data.naming
    readable = {c for name in GROUPS for c in groups[name]} - set(fold.get("excluded", ()))

    rng = np.random.default_rng(config["eval"]["seed"])
    all_control = data.cells(data.control_condition)
    control = moments(all_control[:, genes])
    pick = rng.choice(all_control.shape[0], size=min(n_cells, all_control.shape[0]),
                      replace=False)
    source = all_control[pick]
    base = source[:, genes].mean(axis=0, dtype=np.float64)
    effects, reals = {}, {}

    def effect(condition: str) -> np.ndarray:
        if condition not in effects:
            cells = predict_cells(model, source, condition, data.pert_index, device, naming)
            effects[condition] = cells[:, genes].mean(axis=0, dtype=np.float64) - base
        return effects[condition]

    def real(condition: str) -> tuple:
        if condition not in readable:
            raise SystemExit(f"{condition} is not a training or validation condition; its "
                             f"real cells must not be read here")
        if condition not in reals:
            reals[condition] = moments(data.cells(condition)[:, genes])
        return reals[condition]

    out = {"genes": len(genes), "rows": {}, "dropped": {}, "composition": {}}
    for name in GROUPS:
        rows, dropped = [], 0
        for condition in groups[name]:
            if condition not in readable or data.cells(condition).shape[0] < 2:
                continue
            row = condition_row(effect(condition), real(condition), control)
            if not row["usable"]:
                dropped += 1
                continue
            rows.append({"condition": condition, **row})
        out["rows"][name], out["dropped"][name] = rows, dropped

    for name in ("train doubles", "test doubles"):
        own, real_add, our_add = np.zeros(2), np.zeros(2), np.zeros(2)
        n_own = n_add = 0
        for row in out["rows"][name]:
            a, b = naming.genes(row["condition"])
            P = effects[row["condition"]]
            M = effect(naming.single(a)) + effect(naming.single(b))
            own += (float(P @ M), float(M @ M))
            n_own += 1
            singles = [next((f for f in naming.single_forms(g) if f in readable), None)
                       for g in (a, b)]
            if None in singles:
                continue
            (Da, na), (Db, nb) = real(singles[0]), real(singles[1])
            A = Da + Db - 2.0 * control[0]
            # The sum's own noise sits in the regressor; the shared control sits in both.
            A2 = float(A @ A) - na - nb - 4.0 * control[1]
            D = real(row["condition"])[0] - control[0]
            real_add += (float(D @ A) - 2.0 * control[1], A2)
            our_add += (float(P @ A), A2)
            n_add += 1
        out["composition"][name] = {
            "own": own[0] / own[1] if n_own else np.nan, "n_own": n_own,
            "real_add": real_add[0] / real_add[1] if n_add else np.nan,
            "our_add": our_add[0] / our_add[1] if n_add else np.nan, "n_add": n_add}
    return out


def strong_cut(result: dict) -> float:
    held = result["rows"]["test doubles"]
    return float(np.median([r["D2"] for r in held])) if held else np.inf


def spread(values: list[float]) -> str:
    values = np.asarray(values, float)
    sd = values.std(ddof=1) if len(values) > 1 else float("nan")
    return f"{values.mean():>7.3f} ({sd:.3f})"


def report(family: str, prefix: str, results: list[dict]) -> dict:
    print(f"\n=== {family}: {prefix} ({len(results)} seeds, mean (sd over seeds), "
          f"{results[0]['genes']} genes) ===")
    print(f"{'group':<26}{'n':>4}{'left out':>10}  {'size':<16}{'median size':<16}"
          f"{'cos':<16}{'s*':<16}")
    sizes = {}
    for name in GROUPS:
        for label, strong in (("", False), (", strong", True)):
            if strong and "doubles" not in name:
                continue
            stats = []
            for result in results:
                cut = strong_cut(result) if strong else -np.inf
                stats.append(pooled([r for r in result["rows"][name] if r["D2"] >= cut]))
            if not stats[0]["n"]:
                continue
            sizes[(name, strong)] = float(np.mean([s["size"] for s in stats]))
            left = "" if strong else str(results[0]["dropped"][name])
            print(f"{SHOWN[name] + label:<26}{stats[0]['n']:>4}{left:>10}"
                  + "".join(f"  {spread([s[k] for s in stats])}"
                            for k in ("size", "median", "cos", "s*")))
    print(f"\n  {'composition':<24}{'n':>4}  {'P_ab/(P_a+P_b)':<18}{'n':>4}  "
          f"{'real/add':<16}{'ours/add':<16}")
    for name in ("train doubles", "test doubles"):
        c = [r["composition"][name] for r in results]
        if not c[0]["n_own"]:
            continue
        tail = (f"  {spread([x['real_add'] for x in c])}  {spread([x['our_add'] for x in c])}"
                if c[0]["n_add"] else "   (a single is held out)")
        print(f"  {SHOWN[name]:<24}{c[0]['n_own']:>4}  {spread([x['own'] for x in c]):<18}"
              f"{c[0]['n_add']:>4}{tail}")
    return sizes


def ceilings(prefix: str, family: str, block: str, tag: str) -> None:
    runs = our_runs(prefix, family, block, tag)
    table: dict[str, list] = {}
    for d, scored in runs:
        plain = evaluate(d)
        rows = [plain["rows"][n] for n in d["names"]]
        real = np.array([r["|D|"] for r in rows])
        pred = np.array([r["|P|"] for r in rows])
        if np.isfinite(scored) and abs(plain["DS"] - scored) > 1e-6:
            print(f"  WARNING {family}: DS recomputed {plain['DS']:.4f}, cell-eval wrote "
                  f"{scored:.4f}")
        one = float(np.sqrt((real ** 2).sum() / (pred ** 2).sum()))
        settings = {"as scored": None, "one factor": np.full(len(rows), one),
                    "real size": real / np.maximum(pred, 1e-12),
                    "best MSE": np.array([r["s*"] for r in rows])}
        for label, scale in settings.items():
            e = plain if scale is None else evaluate(d, scale)
            table.setdefault(label, []).append((e["DS"], e["mse"],
                                                1.0 if scale is None else float(scale.mean())))
    print(f"\n  ceilings, {family} {block}, 128-cell exports (bounds: they use the answers)")
    print(f"  {'':<12}{'DS':<18}{'MSE':<12}{'mean factor':>12}")
    for label, values in table.items():
        ds, mse, factor = np.array(values).T
        print(f"  {label:<12}{spread(list(ds)):<18}{mse.mean():<12.5f}{factor.mean():>12.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("families", nargs="+", choices=list(BLOCKS))
    parser.add_argument("--ours", required=True, help="a val_queue.py arm, <name>_<arm>")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-cells", type=int, default=2048,
                        help="control cells each prediction is averaged over")
    parser.add_argument("--results-tag", default="ce0542")
    parser.add_argument("--no-ceilings", action="store_true",
                        help="skip the part that reads the 128-cell exports")
    args = parser.parse_args()
    # The saved configs hold paths relative to the repository root.
    os.chdir(ROOT)

    for family in args.families:
        runs = [r for r in sorted(glob.glob(os.path.join("results", "runs",
                                                         f"{args.ours}_{family}_s*")))
                if os.path.exists(os.path.join(r, "checkpoint.pt"))]
        if not runs:
            raise SystemExit(f"no finished run matches results/runs/{args.ours}_{family}_s*")
        results = []
        for run in runs:
            print(f"measuring {run} ...", file=sys.stderr, flush=True)
            results.append(measure(run, args.device, args.n_cells))
        sizes = report(family, args.ours, results)
        if family == "t1v":
            print("\n  VERDICT (rule in this file's header): "
                  + verdict(sizes.get(("train doubles", True), np.nan),
                            sizes.get(("test doubles", True), np.nan)))
        if not args.no_ceilings:
            for block in BLOCKS[family]:
                ceilings(args.ours, family, block, args.results_tag)


if __name__ == "__main__":
    main()
