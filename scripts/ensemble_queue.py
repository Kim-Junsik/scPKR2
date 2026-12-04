"""Seed ensembles of the finished TEST runs, scored like the published tables.

    python scripts/ensemble_queue.py --out e0 --arm t1=V t2=base t3=base --effect-scale t1=1.2 t2=1.2 --sources matched --gpus 0 1 2 3 --slots 2
    python scripts/ensemble_queue.py --out e1 --arm t1=V t2=base t3=base --effect-scale t1=1.2 t2=1.2 --closed-form t1=0.75 t2=0.75 t3=0.75 --gpus 0 1 2 3 --slots 2

    python scripts/ensemble_queue.py --out c1 --arm t1=base t2=base t3=base --effect-scale t1=1.2 t2=1.2 --cic --gpus 0 1 2 3 --slots 2

--cic scores the sample gate of the same ensembles under the changes-in-changes
realisation (src/eval/cic.py, run_celleval.py --cic); compare.sh then adds a row per table,
the ensembles with DE read from it.

--closed-form scores the same ensemble folders under the closed-form blend
(src/eval/closed_form.py, run_celleval.py --closed-form); compare.sh then adds a third row
per table, the ensembles read under it.

Every ensemble has the same number of members (--members, default 3), so all three tables
report the same model: an ensemble of that many seeds.
  t1, t2  one ensemble per fold of seeds 0..members-1 (the test runs have 3 seeds a fold)
  t3      the ten seeds in consecutive groups (0-2, 3-5, 6-8 for 3 members); a seed left
          over is not used
An ensemble is a folder holding ensemble.json (src/eval/ensemble.py), named after its runs
with 'ens' after the arm: nEp0fmVens_f0, nEp0fmens_comb_f0, cDfmPens_g0. Those names match
none of test_queue.py's run globs, so the single-run tables are unchanged by them.

Scoring is test_queue.py's: both gates, --bound-mean, 1,000 test-subset HVGs, 128 predicted
cells, cell-eval 0.5.42 --profile full, a marker per (block, gate, reading). Nothing trains:
a member without a checkpoint stops the script before anything is written.

Queues land in results/test/<out>/, with compare.sh: per table the single runs (as already
scored, scale 1, the given sources) against the ensembles at the given scale.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import test_queue as tq  # noqa: E402
import val_queue as vq  # noqa: E402
from src.eval.ensemble import write_manifest  # noqa: E402

SEEDS = {"t1": 3, "t2": 3, "t3": 10}


def ensemble_tag(table: str, arm: str, index: int) -> str:
    x = ("" if arm == "base" else arm) + "ens"
    if table == "t1":
        return f"nEp0fm{x}_f{index}"
    if table == "t2":
        return f"nEp0fm{x}_comb_f{index}"
    return f"cDfmP{x}_g{index}"


def ensemble_glob(table: str, arm: str) -> str:
    x = ("" if arm == "base" else arm) + "ens"
    return {"t1": f"results/runs/nEp0fm{x}_f*", "t2": f"results/runs/nEp0fm{x}_comb_f*",
            "t3": f"results/runs/cDfmP{x}_g*"}[table]


def plan(arms: dict[str, str], members: int) -> list[dict]:
    """One job per ensemble: its tag, table and member run tags."""
    jobs = []
    for table, arm in arms.items():
        if members > SEEDS[table]:
            raise ValueError(f"{table} has {SEEDS[table]} seeds, fewer than {members} members")
        if table == "t3":
            groups = [list(range(g * members, (g + 1) * members))
                      for g in range(SEEDS[table] // members)]
            for index, seeds in enumerate(groups):
                jobs.append({"tag": ensemble_tag(table, arm, index), "table": table, "arm": arm,
                             "members": [tq.tag(table, arm, None, s) for s in seeds]})
        else:
            for fold in range(5):
                jobs.append({"tag": ensemble_tag(table, arm, fold), "table": table, "arm": arm,
                             "members": [tq.tag(table, arm, fold, s) for s in range(members)]})
    return jobs


def blend_spec(blend: tuple[float, float | None] | None) -> tuple[str, str, str]:
    """(run_celleval flags, marker suffix, arm_table label part) of a closed-form blend."""
    if not blend or not blend[0]:
        return "", "", ""
    beta, alpha = blend
    flags = f" --closed-form {beta:g}" + (f" --closed-form-alpha {alpha:g}" if alpha is not None
                                          else "")
    label = f"+cf{beta:g}" + (f"a{alpha:g}" if alpha is not None else "")
    return flags, label.replace("+", "_").replace(".", "p"), label


def score_lines(job: dict, gpu: int, effect: float | None, sources: str,
                blend: tuple[float, float | None] | None = None,
                cic: bool = False) -> list[str]:
    """The scoring half of val_queue.queue_lines, for a folder that is never trained.

    `cic` adds the sample gate once more under the changes-in-changes realisation
    (run_celleval.py --cic); a reading already scored keeps its marker and is skipped."""
    run = f'results/runs/{job["tag"]}'
    scaled = f" --effect-scale {effect:g}" if effect else ""
    suffix = f"_e{effect:g}".replace(".", "p") if effect else ""
    if sources != "random":
        scaled += f" --sources {sources}"
        suffix += "_m"
    flags, marker, _ = blend_spec(blend)
    scaled += flags
    suffix += marker
    lines = [f'echo "=== {job["tag"]} ==="']
    for block in tq.TABLES[job["table"]][0]:
        for gate, extra in [("soft", ""), ("sample", "")] + ([("sample", " --cic")]
                                                             if cic else []):
            marker = f"{run}/.val_scored_{block}_{gate}{suffix}{'_cic' if extra else ''}"
            lines += [f'if [ ! -f "{marker}" ]; then',
                      f'  CUDA_VISIBLE_DEVICES={gpu} python scripts/run_celleval.py {run} '
                      f'--gate {gate} --bound-mean --infer-top-gene 1000 --pred-cells 128 '
                      f'--results-tag ce0542 --profile full --celleval-python "$CELLEVAL_PY" '
                      f'--threads "$THREADS" --group {block}{scaled}{extra}',
                      f'  touch "{marker}"',
                      "fi"]
    return lines + [""]


def reading(effect: float | None, sources: str) -> str:
    return (f"{effect:g}" if effect else "") + ("m" if sources == "matched" else "")


def compare_lines(arms: dict[str, str], effects: dict[str, float], sources: str,
                  blends: dict | None = None, cic: bool = False) -> list[str]:
    """Per table: the single runs, the ensembles, and with a closed-form blend the same
    ensembles read under it; with `cic` the ensembles once more, DE read from the
    changes-in-changes export."""
    lines = ["#!/bin/sh", "# Generated by scripts/ensemble_queue.py. Run from the repo root.",
             'cd "$(dirname "$0")/../../.."', ""]
    for table, arm in arms.items():
        single = reading(None, sources)
        ens = reading(effects.get(table), sources)
        labels = [(f"{arm}{':' + single if single else ''}", tq.run_glob(table, arm)),
                  (f"{arm}ens{':' + ens if ens else ''}", ensemble_glob(table, arm))]
        _, _, blended = blend_spec((blends or {}).get(table))
        if blended:
            labels.append((f"{arm}ens:{ens}{blended}", ensemble_glob(table, arm)))
        if cic:
            labels.append((f"{arm}ens:{ens}{blended}+cic", ensemble_glob(table, arm)))
        globs = " ".join(f"{name}='{pattern}'" for name, pattern in labels)
        for group, export in tq.TABLES[table][1]:
            flag = " --group-export" if export else ""
            lines += [f'echo "=== {table} {group} ==="',
                      f"python scripts/arm_table.py --group {group}{flag} --device cuda "
                      f"--per-run {globs}", ""]
    return lines


def queue_header(count: int, gpu: int, slot: str) -> list[str]:
    return ["#!/bin/sh",
            "# Generated by scripts/ensemble_queue.py. One queue, sequential.",
            f"# {count} ensembles on GPU {gpu}, slot {slot}. Nothing trains.",
            "set -e", 'cd "$(dirname "$0")/../../.."',
            'CELLEVAL_PY="${CELLEVAL_PY:-.env-ce-scdfm/bin/python}"',
            'THREADS="${THREADS:-8}"',
            "# numpy and torch otherwise start one thread per core in EVERY process: eight",
            "# queues loading three models each oversubscribed the machine past an hour.",
            'export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" '
            'OPENBLAS_NUM_THREADS="$THREADS"',
            'if [ ! -x "$CELLEVAL_PY" ]; then echo "no scoring interpreter at $CELLEVAL_PY" >&2; '
            "exit 2; fi",
            ""]


def warm_string_cache(jobs: list[dict]) -> None:
    """Compute the STRING embedding once here, so the queues all read it from disk."""
    import torch

    from src.data.knowledge import string_embedding

    done = set()
    for job in jobs:
        path = os.path.join("results", "runs", job["members"][0], "checkpoint.pt")
        config = torch.load(path, map_location="cpu", weights_only=False)["config"]
        if config["model"].get("perturbation_knowledge", "none") not in ("string", "string_esm"):
            continue
        key = (config["data"]["string_dir"], int(config["model"].get("knowledge_min_score", 700)),
               int(config["model"].get("knowledge_dim", 64)))
        if key not in done:
            string_embedding(*key)
            done.add(key)
            print(f"  STRING embedding cached in {key[0]} (score >= {key[1]}, {key[2]} dims)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="results/test/<out>; letters and digits")
    parser.add_argument("--arm", nargs="+", required=True, metavar="TABLE=ARM",
                        help="which runs to ensemble per table: t1=V t2=base t3=base")
    parser.add_argument("--effect-scale", nargs="*", default=[], metavar="TABLE=S")
    parser.add_argument("--sources", default="matched", choices=["random", "matched"])
    parser.add_argument("--closed-form", nargs="*", default=[], metavar="TABLE=BETA",
                        help="score the ensembles under the closed-form blend BETA "
                             "(run_celleval.py --closed-form) instead of as they are")
    parser.add_argument("--closed-form-alpha", nargs="*", default=[], metavar="TABLE=A",
                        help="that ridge's strength (default: leave-one-condition-out)")
    parser.add_argument("--cic", action="store_true",
                        help="score the sample gate only, under the changes-in-changes "
                             "realisation (run_celleval.py --cic); compare.sh adds a row "
                             "per table with DE read from it")
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--slots", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if not vq.NAME.match(args.out):
        raise SystemExit(f"--out must be letters and digits only, got {args.out!r}")
    arms, effects = {}, {}
    for item in args.arm:
        table, _, arm = item.partition("=")
        if table not in tq.TABLES or not arm:
            raise SystemExit(f"--arm takes t1=ARM t2=ARM t3=ARM, got {item!r}")
        arms[table] = arm
    for item in args.effect_scale:
        table, _, value = item.partition("=")
        if table not in arms or not value:
            raise SystemExit(f"--effect-scale names a table without --arm: {item!r}")
        effects[table] = float(value)
    blends, alphas = {}, {}
    for option, store in ((args.closed_form, blends), (args.closed_form_alpha, alphas)):
        for item in option:
            table, _, value = item.partition("=")
            if table not in arms or not value:
                raise SystemExit(f"--closed-form(-alpha) names a table without --arm: {item!r}")
            store[table] = float(value)
    if set(alphas) - set(blends):
        raise SystemExit("--closed-form-alpha for a table without --closed-form")
    blends = {t: (b, alphas.get(t)) for t, b in blends.items()}

    jobs = plan(arms, args.members)
    missing = [m for j in jobs for m in j["members"]
               if not os.path.exists(os.path.join("results", "runs", m, "checkpoint.pt"))]
    if missing:
        raise SystemExit(f"members without a checkpoint: {', '.join(missing)}")
    for job in jobs:
        write_manifest(os.path.join("results", "runs", job["tag"]),
                       [os.path.join("results", "runs", m) for m in job["members"]])
    warm_string_cache(jobs)

    queues = [(gpu, chr(ord("a") + s)) for s in range(args.slots) for gpu in args.gpus]
    out_dir = os.path.join("results", "test", args.out)
    os.makedirs(out_dir, exist_ok=True)
    for index, (gpu, slot) in enumerate(queues):
        mine = jobs[index::len(queues)]
        lines = queue_header(len(mine), gpu, slot)
        for job in mine:
            lines += score_lines(job, gpu, effects.get(job["table"]), args.sources,
                                 blends.get(job["table"]), args.cic)
        lines += ['echo "=== queue done ==="', ""]
        path = os.path.join(out_dir, f"gpu{gpu}{slot}.sh")
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines))
        os.chmod(path, 0o755)
        print(f"  sh {os.path.abspath(path)}   ({len(mine)} ensembles)")
    path = os.path.join(out_dir, "compare.sh")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(compare_lines(arms, effects, args.sources, blends, args.cic)))
    os.chmod(path, 0o755)
    print(f"  sh {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
