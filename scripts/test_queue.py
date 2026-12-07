"""Queues on the TEST folds: rescore the final runs and train arms beside them, scored like
the published tables.

    python scripts/test_queue.py --out t0 --sources matched --arms V=train.virtual_weight=1 --arms-for V=t1,t3 --gpus 0 1 2 3 --slots 2
    python scripts/test_queue.py --out t1 --sources matched --effect-scale t1=1.2 --gpus 0 1 2 3 --slots 2
    python scripts/test_queue.py --out d1 --arms dom=model.generator_dominance=true --tables t1 --sources matched --effect-scale t1=1.3 --no-base --gpus 0 1 2 3 --slots 2

base is the final model of 2026-11-06 under its own tags - nEp0fm_f<f>_s<s> (Table 1),
nEp0fm_comb_f<f>_s<s> (Table 2), cDfmP_s<s> (Table 3) - trained by scripts/final_p0.sh and
scripts/metric_arms.sh with exactly the settings below. Its checkpoints exist, so a base job
only scores. An arm X trains beside it as nEp0fmX_f<f>_s<s>, nEp0fmX_comb_f<f>_s<s>,
cDfmPX_s<s>, with the base settings plus the arm's overrides.

Scoring is val_queue.py's: both gates, --bound-mean, 1,000 test-subset HVGs, 128 predicted
cells, cell-eval 0.5.42 --profile full, a marker per (block, gate, reading) so a restarted
queue skips what is done. Table 1 exports with --group all, the folder the published row was
read from; Table 2 exports its Single and Double blocks apart.

Queues land in results/test/<out>/ with two tables of arm_table.py commands:
compare_base.sh (the final runs, as scored before and as rescored - ready as soon as the
base jobs finish) and compare.sh (every arm).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import val_queue as vq  # noqa: E402

NORMAN_RAW = "data.raw_h5ad=data/norman/norman.h5ad"
COMBO_CACHE = "assets/combosciplex_scanpy5000_additive_scdfm7_fold0.h5ad"
COMBO_DATA = [
    "data.raw_h5ad=data/combosciplex/combosciplex.h5ad",
    "data.control_label=control",
    "data.normalise_from_counts=counts",
    "data.n_hvg=5000",
    "data.hvg_criterion=scanpy",
    "split.source=list",
    "split.method=additive",
    "split.fold=0",
]
HVG = ["data.force_include_targets=true", "data.exclude_test_from_hvg=true"]


def norman(method: str, fold: int) -> tuple[list[str], list[str], str]:
    """(train data overrides, cache build overrides, cache) as scripts/final_p0.sh had them."""
    split = ["split.source=reference", f"split.method={method}", f"split.fold={fold}"]
    build = [NORMAN_RAW, "data.n_hvg=5000", "data.hvg_criterion=scanpy", *HVG, *split]
    return [NORMAN_RAW, *split], build, f"assets/norman_scanpy5000_{method}_fold{fold}.h5ad"


NORMAN_MODEL = ["train.epochs=250", "model.perturbation_dropout=0",
                "model.perturbation_knowledge=string"]
COMBO_MODEL = ["train.epochs=2500", "model.perturbation_dropout=0.25",
               "model.perturbation_knowledge=none", "train.pearson_weight=10",
               "train.discrim_weight=0"]

# table -> exported blocks, compare readings (arm_table --group, --group-export), run glob
TABLES = {
    "t1": (["all"], [("double", False)]),
    "t2": (["single", "double"], [("single", True), ("double", True)]),
    "t3": (["all"], [("all", False)]),
}


def tag(table: str, arm: str, fold: int | None, seed: int) -> str:
    x = "" if arm == "base" else arm
    if table == "t1":
        return f"nEp0fm{x}_f{fold}_s{seed}"
    if table == "t2":
        return f"nEp0fm{x}_comb_f{fold}_s{seed}"
    return f"cDfmP{x}_s{seed}"


def run_glob(table: str, arm: str) -> str:
    x = "" if arm == "base" else arm
    return {"t1": f"results/runs/nEp0fm{x}_f*_s*",
            "t2": f"results/runs/nEp0fm{x}_comb_f*_s*",
            "t3": f"results/runs/cDfmP{x}_s?"}[table]


def plan(arms: dict[str, list[str]], arms_for: dict[str, set[str]], tables: list[str],
         queues: list[tuple[int, str]], base: bool = True) -> list[dict]:
    """`base` False leaves the final runs out: only the arms train and score, so an arm
    scored under a reading chosen for it alone does not rescore base under that reading."""
    for label in arms:
        if not vq.NAME.match(label) or label == "base":
            raise ValueError(f"arm names are letters and digits, not 'base': {label!r}")
    jobs = []
    for table in tables:
        blocks = TABLES[table][0]
        for arm, extra in [("base", [])] * base + [*arms.items()]:
            if arm != "base" and arm in arms_for and table not in arms_for[arm]:
                continue
            if table == "t3":
                cases = [(None, seed, COMBO_DATA, COMBO_DATA + HVG, COMBO_CACHE, COMBO_MODEL)
                         for seed in range(10)]
            else:
                method = "additive" if table == "t1" else "combinations"
                cases = []
                for fold in range(5):
                    data, build, cache = norman(method, fold)
                    cases += [(fold, seed, data, build, cache, NORMAN_MODEL) for seed in range(3)]
            for fold, seed, data, build, cache, model in cases:
                jobs.append({
                    "tag": tag(table, arm, fold, seed), "table": table, "arm": arm,
                    "family": table, "seed": seed, "cache": cache, "blocks": blocks,
                    "data": build,
                    "overrides": vq.COMMON_TRAIN + data + [f"data.cache_h5ad={cache}"] + model
                                 + [f"train.seed={seed}"] + extra,
                })
    # Scoring-only base jobs first, so the final runs' table is ready within hours; then the
    # longest training first (ComboSciPlex runs ten times the epochs).
    jobs.sort(key=lambda j: (j["arm"] != "base", j["table"] != "t3", j["table"], j["tag"]))
    for index, job in enumerate(jobs):
        job["gpu"], job["slot"] = queues[index % len(queues)]
    return jobs


def compare_lines(jobs: list[dict], base_only: bool) -> list[str]:
    lines = ["#!/bin/sh", "# Generated by scripts/test_queue.py. Run from the repo root.",
             'cd "$(dirname "$0")/../../.."', ""]
    for table in TABLES:
        mine = [j for j in jobs if j["table"] == table]
        if not mine:
            continue
        effect, sources = mine[0].get("effect"), mine[0].get("sources", "random")
        reading = (f"{effect:g}" if effect else "") + ("m" if sources == "matched" else "")
        arms = [a for a in dict.fromkeys(j["arm"] for j in mine) if not base_only or a == "base"]
        # base as scored for the tables, then every arm as rescored now
        labels = [("base", "")] + ([(arm, f":{reading}") for arm in arms] if reading else
                                   [(arm, "") for arm in arms if arm != "base"])
        globs = " ".join(f"{arm}{spec}='{run_glob(table, arm)}'" for arm, spec in labels)
        for group, export in TABLES[table][1]:
            flag = " --group-export" if export else ""
            lines += [f'echo "=== {table} {group} ==="',
                      f"python scripts/arm_table.py --group {group}{flag} --device cuda --per-run "
                      f"{globs}", ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="results/test/<out>; letters and digits")
    parser.add_argument("--arms", nargs="*", default=[],
                        help='label="key=value ..." trained beside the final runs')
    parser.add_argument("--arms-for", nargs="*", default=[], help="label=t1,t3")
    parser.add_argument("--tables", nargs="+", default=list(TABLES), choices=list(TABLES))
    parser.add_argument("--sources", default="random", choices=["random", "matched"])
    parser.add_argument("--effect-scale", nargs="*", default=[], metavar="TABLE=S")
    parser.add_argument("--no-base", action="store_true",
                        help="train and score the arms only, not the final runs")
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if not vq.NAME.match(args.out):
        raise SystemExit(f"--out must be letters and digits only, got {args.out!r}")

    arms = {}
    for item in args.arms:
        label, _, value = item.partition("=")
        arms[label] = value.split()
    arms_for = {}
    for item in args.arms_for:
        label, _, value = item.partition("=")
        if label not in arms:
            raise SystemExit(f"--arms-for names an unknown arm {label!r}")
        arms_for[label] = set(value.split(","))
    effects = {}
    for item in args.effect_scale:
        table, _, value = item.partition("=")
        if table not in TABLES or not value:
            raise SystemExit(f"--effect-scale takes t1=S t2=S t3=S, got {item!r}")
        effects[table] = float(value)
    if not arms and args.sources == "random" and not effects:
        raise SystemExit("nothing to do: the final runs are already scored this way")

    queues = [(gpu, chr(ord("a") + s)) for s in range(args.slots) for gpu in args.gpus]
    if args.no_base and not arms:
        raise SystemExit("--no-base with no --arms leaves nothing to do")
    jobs = plan(arms, arms_for, args.tables, queues, base=not args.no_base)
    for job in jobs:
        job["effect"] = effects.get(job["table"])
        job["pred_cells"] = 128
        job["sources"] = args.sources
    out_dir = os.path.join("results", "test", args.out)
    os.makedirs(out_dir, exist_ok=True)
    caches: dict[str, list[str]] = {}
    for job in jobs:
        caches.setdefault(job["cache"], job["data"])
    for index, (gpu, slot) in enumerate(queues):
        mine = [job for job in jobs if job["gpu"] == gpu and job["slot"] == slot]
        path = os.path.join(out_dir, f"gpu{gpu}{slot}.sh")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(vq.queue_lines(mine, gpu, slot, index == 0, caches)))
        os.chmod(path, 0o755)
        print(f"  sh {os.path.abspath(path)}   ({len(mine)} runs)")
    for name, base_only in (("compare_base.sh", True), ("compare.sh", False)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(compare_lines(jobs, base_only)))
        os.chmod(path, 0o755)
        print(f"  then: sh {os.path.abspath(path)}")
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({"jobs": jobs}, handle, indent=2)
    print(f"{len(jobs)} runs over {len(queues)} queues -> {out_dir}")


if __name__ == "__main__":
    main()
