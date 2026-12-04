"""Score a trained run with cell-eval 0.5.42.

Runs in two steps because cell-eval needs its own interpreter:

  1. this environment  - load the checkpoint, transport control cells, write
                         pred.h5ad / real.h5ad
  2. .env-celleval     - run MetricsEvaluator on those two files

    python scripts/run_celleval.py results/runs/<tag>
    python scripts/run_celleval.py results/runs/<tag> --profile full
    python scripts/run_celleval.py results/runs/<tag> --export-only
    python scripts/run_celleval.py results/runs/<tag> --score-only

Step 1 runs anywhere; step 2 needs the interpreter that holds cell-eval. When the
repo is shared between a Linux container and a Windows host and .env-celleval is
the Windows one, split it: --export-only in the container, --score-only on Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# NOTHING HEAVY AT MODULE LEVEL. --score-only reads two h5ad files and shells out to the
# cell-eval interpreter; it uses neither torch nor the model. Importing them here anyway
# meant the machine that only scores had to carry the whole training stack - torch,
# scanpy, the lot - to run a step that never touches it. The export branch imports what it
# needs, where it needs it.
#
# `splits`, `ConditionNaming` and `PerturbationData` were imported here and never used at
# all; they are gone.
#
# These two are the column and label cell-eval expects and they are plain strings, so they
# are restated rather than imported from src.eval.celleval, which pulls in anndata and
# pandas. src/eval/celleval.py remains the definition; a disagreement would be caught by
# the export failing to produce a file the scorer can read.
PERT_COL = "target"
CONTROL_LABEL = "non-targeting"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CELLEVAL_WINDOWS = os.path.join(REPO_ROOT, ".env-celleval")
CELLEVAL_LINUX = os.path.join(REPO_ROOT, ".env-celleval-linux")
SETUP_HINT = "sh scripts/setup_celleval_linux.sh"


def candidate_interpreters() -> list[str]:
    """Interpreters that might hold cell-eval, best first.

    The Linux venv is offered first, and the Windows .exe is offered ONLY on
    Windows. That ordering is the fix for the case that actually bites: with the
    repo mounted into a container, .env-celleval/python.exe is visible, so
    os.path.exists says yes, but exec'ing it there dies with
    `WSL ERROR: UtilBindVsockAnyPort ... socket failed` - a message that names
    neither the file nor the reason.
    """
    found = [os.path.join(CELLEVAL_LINUX, "bin", "python"),
             os.path.join(CELLEVAL_WINDOWS, "bin", "python")]
    if os.name == "nt":
        # Scripts/ first: that is where `python -m venv` and `uv venv` put the
        # interpreter on Windows. The bare python.exe below is the EMBEDDED
        # distribution the repo shipped with - DLLs/, Library/, python311.dll and
        # no Scripts/ - which is a different layout, so looking only for it left
        # a perfectly good venv undiscovered.
        found.append(os.path.join(CELLEVAL_WINDOWS, "Scripts", "python.exe"))
        found.append(os.path.join(CELLEVAL_LINUX, "Scripts", "python.exe"))
        found.append(os.path.join(CELLEVAL_WINDOWS, "python.exe"))
    return found


def imports_cell_eval(interpreter: str) -> bool:
    try:
        return subprocess.run([interpreter, "-c", "import cell_eval"],
                              capture_output=True).returncode == 0
    except OSError:
        return False


def find_celleval_python(override: str | None = None) -> str:
    """The interpreter that holds cell-eval.

    Absolute and OS-normalised: CreateProcess on Windows does not resolve a
    relative forward-slash path even when os.path.exists accepts it.

    Candidates are PROBED, not merely checked for existence. A venv that was
    created but never installed into - an interrupted setup leaves exactly that -
    would otherwise shadow a working interpreter, and the run would die on
    ModuleNotFoundError naming the empty venv rather than falling through to the
    python that does have cell-eval.
    """
    explicit = override or os.environ.get("CELLEVAL_PYTHON")
    if explicit:
        # Returned unprobed on purpose: an explicit choice that does not work
        # should say so (check_runnable) rather than be silently replaced.
        return os.path.normpath(os.path.abspath(explicit))

    tried = []
    for candidate in candidate_interpreters():
        if not os.path.exists(candidate):
            continue
        if imports_cell_eval(candidate):
            return os.path.normpath(candidate)
        tried.append(candidate)
    # This very interpreter. The split environment exists because of a dependency
    # conflict, but an image that already carries cell-eval makes it pointless.
    if imports_cell_eval(sys.executable):
        return sys.executable

    stranded = os.path.exists(os.path.join(CELLEVAL_WINDOWS, "python.exe"))
    detail = ("\n.env-celleval holds a WINDOWS interpreter, which cannot run here."
              if stranded and os.name != "nt" else "")
    empty = ("\nfound but without cell-eval: " + ", ".join(tried) +
             "\n  (an interrupted setup leaves an empty venv - delete it)"
             if tried else "")
    raise SystemExit(
        f"no usable cell-eval interpreter found.{detail}{empty}\n"
        f"Install it here:  pip install 'cell-eval==0.5.42'\n"
        f"Or build a separate env:  {SETUP_HINT}\n"
        f"Or point at one with --celleval-python / $CELLEVAL_PYTHON.")


def check_runnable(interpreter: str) -> None:
    """Fail before the export, not after it.

    Exporting transports every test condition and writes two ~200 MB files; doing
    that first and only then discovering the interpreter cannot start wastes the
    expensive half of the job.
    """
    if interpreter.endswith(".exe") and os.name != "nt":
        raise SystemExit(
            f"{interpreter} is a Windows interpreter and this is not Windows.\n"
            f"Build the Linux one instead:  {SETUP_HINT}")
    try:
        probe = subprocess.run([interpreter, "-c", "import cell_eval"],
                               capture_output=True, text=True)
    except FileNotFoundError:
        # A venv built on one machine is not on the next one, and the bare OSError
        # traceback names neither that nor how to build it.
        raise SystemExit(
            f"{interpreter} does not exist on this machine.\n"
            f"Build it with:  {SETUP_HINT}\n"
            f"The published-table scorer (.env-ce-scdfm) is built with:\n"
            f"  python -m venv .env-ce-scdfm && "
            f".env-ce-scdfm/bin/pip install -r requirements-celleval-scdfm.txt")
    if probe.returncode != 0:
        raise SystemExit(f"{interpreter} cannot import cell_eval:\n"
                         f"{probe.stderr[-1000:]}\nBuild it with:  {SETUP_HINT}")

# Put in front of SCORING_SCRIPT by run_scorer. Before its DE test, pdex 0.1.21 copies
# the whole matrix, densified, into ONE POSIX shared-memory segment, whatever the
# worker count. For VCC that is 170,846 x 18,080 float32 = 12.4 GB, and a container's
# /dev/shm is often 8 GB (exit -7, SIGBUS). A norman table needs ~50 MB, which a Docker
# default /dev/shm of 64 MB barely holds.
#
# With PDEX_SHM_DIR set, the segment becomes a file in that directory, mapped the same
# way. pdex reaches it only through its module-level SharedMemory name (create=, size=,
# name=, .name, .buf, .close(), .unlink()), so that name is the one thing replaced. The
# matrix, the tests and the single BH correction over all perturbations are untouched.
#
# It runs at module level, outside the __main__ guard, on purpose. Forked workers
# inherit the patched module, and spawned workers re-run this block when they re-import
# the script.
SHM_PATCH = '''
import os as _os
if _os.environ.get("PDEX_SHM_DIR"):
    import mmap as _mmap
    import uuid as _uuid

    class _FileSharedMemory:
        def __init__(self, name=None, create=False, size=0):
            directory = _os.environ["PDEX_SHM_DIR"]
            if create:
                name = name or "pdex_%d_%s" % (_os.getpid(), _uuid.uuid4().hex[:8])
                path = _os.path.join(directory, name)
                fd = _os.open(path, _os.O_CREAT | _os.O_EXCL | _os.O_RDWR, 0o600)
                try:
                    _os.ftruncate(fd, size)
                except BaseException:
                    _os.close(fd)
                    raise
            else:
                path = _os.path.join(directory, name)
                fd = _os.open(path, _os.O_RDWR)
                size = _os.fstat(fd).st_size
            try:
                self._mmap = _mmap.mmap(fd, size)
            finally:
                _os.close(fd)
            self._buf = memoryview(self._mmap)
            self._name, self._size, self._path = name, size, path

        name = property(lambda self: self._name)
        size = property(lambda self: self._size)
        buf = property(lambda self: self._buf)

        def close(self):
            if self._buf is not None:
                self._buf.release()
                self._buf = None
            if self._mmap is not None:
                self._mmap.close()
                self._mmap = None

        def unlink(self):
            try:
                _os.unlink(self._path)
            except FileNotFoundError:
                pass

    import pdex._single_cell as _pdex_single_cell
    _pdex_single_cell.SharedMemory = _FileSharedMemory
'''


def run_scorer(interpreter: str, script_dir: str, argv: list[str],
               shm_dir: str | None = None) -> subprocess.CompletedProcess:
    """Write SHM_PATCH + SCORING_SCRIPT to script_dir/_score.py and run it.

    pdex's shared matrix is kept as a file in a fresh folder under `shm_dir` (default:
    script_dir), so a small /dev/shm cannot kill the scorer. The folder is removed
    afterwards, also when the scorer dies: pdex only unlinks its segment on success.
    shm_dir="dev" keeps pdex's own /dev/shm segment.
    """
    import shutil
    import tempfile
    script = os.path.normpath(os.path.abspath(os.path.join(script_dir, "_score.py")))
    with open(script, "w", encoding="utf-8") as handle:
        handle.write(SHM_PATCH + SCORING_SCRIPT)
    # The child is told to emit utf-8, so the parent must DECODE utf-8. Left to the
    # locale it decodes as cp949 on a Korean Windows and every non-ascii byte comes
    # back mangled.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    folder = None
    if shm_dir != "dev":
        base = os.path.abspath(shm_dir or script_dir)
        os.makedirs(base, exist_ok=True)
        folder = tempfile.mkdtemp(prefix="pdex_shm_", dir=base)
        env["PDEX_SHM_DIR"] = folder
    try:
        return subprocess.run([interpreter, script, *argv], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", env=env)
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)


# Kept as a string and run by the other interpreter; importing cell_eval here
# would fail, which is the whole reason for the split.
#
# The __main__ guard is REQUIRED, not stylistic. cell-eval parallelises with
# multiprocessing, and on Windows (spawn start method) each child re-imports the
# main module - without the guard every child re-runs the whole script and spawns
# more children, so the run never terminates and never errors either. That is what
# made the first attempts appear to hang.
SCORING_SCRIPT = '''
import sys, json
import multiprocessing

# The console codepage is not always utf-8 - cp949 on a Korean Windows - and
# polars draws its tables with box characters. Without this the process dies on
# UnicodeEncodeError AFTER results.csv and agg_results.csv are already on disk,
# so a finished scoring run is reported as a failure.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def main():
    from cell_eval import MetricsEvaluator
    pred, real, outdir, profile, control, pert_col, threads = sys.argv[1:8]
    evaluator = MetricsEvaluator(
        adata_pred=pred, adata_real=real,
        control_pert=control, pert_col=pert_col,
        outdir=outdir, allow_discrete=False, num_threads=int(threads))
    results, agg = evaluator.compute(profile=profile, break_on_error=False)
    # ASCII only, deliberately. polars renders tables with box-drawing characters,
    # and printing those through a cp949 console produced mojibake at best and a
    # UnicodeEncodeError at worst - after both csv files were already written, so
    # a finished run reported itself as failed. The numbers live in results.csv
    # and agg_results.csv; `sh test.sh --summary --celleval` formats them.
    print(json.dumps({"n_rows": int(results.height),
                      "n_metrics": len(results.columns) - 1,
                      "columns": results.columns[:20]}))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
'''


def celleval_dir(gate: str | None, variant: str | None,
                 bounded: bool = False, pred_cells: int | None = None,
                 baseline: str | None = None, group: str | None = None,
                 effect: float | None = None, sources: str | None = None,
                 closed_form: float | None = None,
                 closed_form_alpha: float | None = None,
                 cic: bool = False) -> str:
    """The export folder for one (gate, variant) reading of a checkpoint.

    scripts/paper_table.py imports THIS function rather than rebuilding the name,
    because a reader that disagrees with the writer reports "no cell-eval yet" for
    an export sitting on disk, or worse joins one reading's L2 to another's columns.
    variant=none keeps the historical name so exports made before the option existed
    still resolve.

    `variant` was v1's magnitude correction and is now the residual calibration, "c,p".
    Punctuation is replaced rather than kept: a directory named celleval_soft_a1.77,0.8
    works on Linux and is a nuisance everywhere else, and these paths are typed by hand.
    """
    name = "celleval" if not gate else f"celleval_{gate}"
    if variant and variant != "none":
        safe = str(variant).replace(",", "p").replace(".", "")
        name = f"{name}_c{safe}"
    # A bounded export holds different cells from an unbounded one of the same run, so it
    # gets its own folder for the same reason a different gate does.
    if bounded:
        name = f"{name}_bounded"
    # The effect scale (eval.effect_scale) changes every predicted cell, so a rescaled
    # export is a different export of the same run. 1 is the run as trained: no suffix.
    if effect is not None and float(effect) != 1.0:
        name = f"{name}_e{float(effect):g}".replace(".", "p")
    # The closed-form blend (eval.closed_form) moves every predicted cell too; its ridge
    # strength goes in the name only when it is set by hand rather than by LOO.
    if closed_form:
        tag = f"_cf{float(closed_form):g}"
        if closed_form_alpha is not None:
            tag += f"a{float(closed_form_alpha):g}"
        name = name + tag.replace(".", "p")
    # The changes-in-changes realisation (eval.cic, src/eval/cic.py) holds other predicted
    # cells than the head's own draw.
    if cic:
        name = f"{name}_cic"
    # A reference prediction has no gate, so it does not carry one in its name.
    if baseline:
        name = f"celleval_baseline_{baseline}"
    # Matched source cells (eval.source_cells) transport other control cells than a random
    # draw, so it is another export of the same run. "random" is the historical name.
    if sources == "matched":
        name = f"{name}_m"
    # Fewer predicted cells is a different export of the same run, not a rerun of it.
    if pred_cells:
        name = f"{name}_n{int(pred_cells)}"
    # One block of the held-out set, exported and scored by itself.
    if group in ("single", "double"):
        name = f"{name}_{group}"
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="a directory holding checkpoint.pt")
    parser.add_argument("--profile", default="minimal",
                        choices=["full", "minimal", "vcc", "de", "anndata"])
    parser.add_argument("--export-only", action="store_true",
                        help="write the h5ad pair and stop")
    parser.add_argument("--score-only", action="store_true",
                        help="score an export that already exists; skips the "
                             "checkpoint, the data and the transport entirely")
    parser.add_argument("--celleval-python", default=None,
                        help="interpreter holding cell-eval, if not .env-celleval")
    parser.add_argument("--threads", type=int, default=1,
                        help="cell-eval worker threads. The DE pass is the whole "
                             "cost of scoring and it ran single-threaded, which "
                             "is why this takes longer than the training does. "
                             "pdex already builds ONE shared matrix for workers "
                             "to read, so raising this does not raise /dev/shm.")
    parser.add_argument("--gate", default=None,
                        choices=["soft", "hard", "sample"],
                        help="override model.hurdle_gate for this scoring only. "
                             "The gate decides how the hurdle head realises the "
                             "binary event at INFERENCE and appears in no training "
                             "loss, so this re-reads the same weights rather than "
                             "changing the model. Results go to celleval_<gate>/ "
                             "so the two scorings of one run cannot overwrite each "
                             "other; without it, celleval/ as usual.")
    parser.add_argument("--infer-top-gene", type=int, default=None,
                        help="score on scanpy-HVG genes of the test subset, as "
                             "scDFM does (their run.sh uses 1000). Without it the "
                             "numbers sit on a different gene space than theirs.")
    parser.add_argument("--max-cells", type=int, default=None,
                        help="cap cells per condition; cell-eval runs a DE test per "
                             "condition, so the full export is slow to score")
    parser.add_argument("--realisation", default="beta",
                        choices=["beta", "gamma", "clamped_gaussian"],
                        help="how a realised magnitude is drawn. beta is supported "
                             "on [0, the gene's observed maximum] with the mean exactly "
                             "right, so a cell cannot leave the range its gene occupies. "
                             "gamma has the right mean and is unbounded - its tail "
                             "reached 62.88 against cell-eval's limit of 15. "
                             "clamped_gaussian is what training assumes and biases the "
                             "mean upward; it reproduces v2's number and nothing else.")
    parser.add_argument("--group", default="all", choices=["all", "single", "double"],
                        help="export and score one block of the held-out conditions by "
                             "itself. DE-Spearman and DS are computed over every "
                             "perturbation in the file, so the Single and Double blocks "
                             "of a split that holds out both must be separate files")
    parser.add_argument("--pred-cells", type=int, default=None,
                        help="predict this many cells per condition instead of matching "
                             "the real count. scDFM's test() uses 128, with the real "
                             "side at full size, so 128 is what reproduces the "
                             "published protocol")
    parser.add_argument("--results-tag", default=None,
                        help="write the scores into this subfolder of the export, so a "
                             "second cell-eval version can score the same export "
                             "without overwriting the first (e.g. ce0542)")
    parser.add_argument("--baseline", default=None, choices=["control", "additive"],
                        help="export a REFERENCE prediction instead of the model's, "
                             "through the same pipeline: `control` is the control cells "
                             "unchanged, `additive` is each control cell plus the true "
                             "single-perturbation shifts, floored at zero. Both are rows "
                             "of the published tables, so scoring them here says whether "
                             "this scorer reproduces those rows - which has to be known "
                             "before a model column from it is compared with them. The "
                             "run is used only for its data and its fold.")
    parser.add_argument("--bound-mean", action="store_true",
                        help="export with the per-cell mean bounded at its gene's "
                             "training maximum. Without it this model's norman exports "
                             "reach 16.51 to 29.77 and cell-eval, whose limit is 15, "
                             "refuses them")
    parser.add_argument("--calibration", default=None, metavar="C,P",
                        help="the per-condition residual scale s = clip(c ||r||^-p, 0, "
                             "s_max), as `dev_rule.py --fit-all` fitted it on the "
                             "validation runs. WITHOUT IT THE RESIDUAL IS APPLIED "
                             "UNSCALED, which is the s=1 row and not what the final "
                             "table reports - on combosciplex the two differ by 0.157 "
                             "of L2. It goes in the folder name for the same reason the "
                             "gate does.")
    parser.add_argument("--effect-scale", type=float, default=None, metavar="S",
                        help="eval.effect_scale: every predicted mean becomes x + S (mu - x) "
                             "before the gate. Chosen per table on the validation splits "
                             "(scripts/delta_scale.py --sweep). Goes in the folder name")
    parser.add_argument("--closed-form", type=float, default=None, metavar="BETA",
                        help="eval.closed_form: every predicted mean becomes "
                             "x + S [(1 - BETA) (mu - x) + BETA C], C the evidence ridge's "
                             "effect fitted on the training conditions "
                             "(src/eval/closed_form.py). Goes in the folder name")
    parser.add_argument("--closed-form-alpha", type=float, default=None, metavar="A",
                        help="eval.closed_form_alpha: that ridge's strength (default: "
                             "leave-one-condition-out over the training conditions)")
    parser.add_argument("--sources", default="random", choices=["random", "matched"],
                        help="eval.source_cells: which control cells are transported. "
                             "matched = the same representative cells for every condition, "
                             "chosen from the control cells alone (src/eval/sources.py). "
                             "Goes in the folder name")
    parser.add_argument("--cic", action="store_true",
                        help="eval.cic (src/eval/cic.py): move each control cell by the "
                             "model's own change, its no-perturbation draw to its condition "
                             "draw rank for rank, so a gene the model leaves alone keeps "
                             "the measured value. --gate sample only.")
    parser.add_argument("--shm-dir", default=None,
                        help="where pdex's shared matrix is kept as a file while "
                             "scoring (default: the results folder); 'dev' keeps "
                             "pdex's own /dev/shm segment")
    args = parser.parse_args()

    calibration = None
    if args.calibration:
        c, _, p = args.calibration.partition(",")
        calibration = {"residual_coefficient": float(c), "residual_power": float(p)}
    # NO CAP AND NO FLOOR. v2 needed both because its mean could be negative and its
    # magnitude mu/q could reach a hundred times the mean; mu >= 0 holds by construction
    # here and q comes from the decoder, so there is nothing to clamp and nothing to
    # bound. If cell-eval refuses an export from this model, that is a defect to find
    # rather than a value to cap.
    if args.gate == "sample":
        calibration = dict(calibration or {})
        calibration["realisation"] = args.realisation
    if args.bound_mean:
        calibration = dict(calibration or {})
        calibration["bound_mean"] = True
    if args.effect_scale is not None:
        calibration = dict(calibration or {})
        calibration["effect_scale"] = float(args.effect_scale)
    if args.sources != "random":
        calibration = dict(calibration or {})
        calibration["source_cells"] = args.sources
    if args.cic:
        if args.gate != "sample" or args.baseline:
            raise SystemExit("--cic realises the sample gate of a model: it needs "
                             "--gate sample and no --baseline")
        calibration = dict(calibration or {})
        calibration["cic"] = True
    if args.closed_form:
        calibration = dict(calibration or {})
        calibration["closed_form"] = float(args.closed_form)
        if args.closed_form_alpha is not None:
            calibration["closed_form_alpha"] = float(args.closed_form_alpha)

    # The gate AND the calibration go in the folder name. Both change the predictions
    # this export holds, so an export made under one must never overwrite an export made
    # under another - that would destroy the uncalibrated baseline the calibrated run is
    # being compared against, silently.
    out_dir = os.path.join(args.run_dir, celleval_dir(
        args.gate, args.calibration, args.bound_mean, args.pred_cells, args.baseline,
        args.group, args.effect_scale, args.sources, args.closed_form,
        args.closed_form_alpha, args.cic))
    export_dir = out_dir
    if args.results_tag:
        # Scores from a second cell-eval version go BESIDE the export, not over the
        # first version's results.csv - the point of scoring twice is to compare them.
        out_dir = os.path.join(export_dir, args.results_tag)
        os.makedirs(out_dir, exist_ok=True)
    interpreter = None
    if not args.export_only:
        # Resolved and probed BEFORE the export, so a broken environment costs
        # seconds instead of the whole transport.
        interpreter = find_celleval_python(args.celleval_python)
        check_runnable(interpreter)

    if args.score_only:
        paths = {"pred": os.path.join(export_dir, "pred.h5ad"),
                 "real": os.path.join(export_dir, "real.h5ad")}
        absent = [p for p in paths.values() if not os.path.exists(p)]
        if absent:
            raise SystemExit(f"--score-only needs an existing export; missing "
                             f"{', '.join(absent)}")
        print(f"scoring the existing export in {export_dir}")
    else:
        checkpoint_path = os.path.join(args.run_dir, "checkpoint.pt")
        from src.eval.ensemble import is_ensemble, members_of
        if is_ensemble(args.run_dir):
            # A seed ensemble (src/eval/ensemble.py): load_run combines its members; the
            # first member's checkpoint says which device the runs were trained on.
            checkpoint_path = os.path.join(members_of(args.run_dir)[0], "checkpoint.pt")
            print(f"seed ensemble of {len(members_of(args.run_dir))} runs")
        if not os.path.exists(checkpoint_path):
            raise SystemExit(f"no checkpoint at {checkpoint_path}")

        # ONE loader, shared with paper_table.py and every diagnostic. scPKFM built its
        # own model here and had to rebuild the anchor table and the magnitude
        # correction alongside it - and for a long while did neither, so five of the
        # paper's eight columns were scored from a different prediction than the sixth
        # without anything saying so. There is nothing left to rebuild: Phi and the
        # additive weights are buffers and travel in the checkpoint.
        import numpy as np
        import torch
        from src.eval.celleval import export
        from src.eval.diagnostics import load_run

        device = "cpu" if not torch.cuda.is_available() else None
        if args.gate:
            print(f"hurdle gate overridden: {args.gate}")
        print("loading the run ...")
        config, data, stats, fold, model = load_run(
            args.run_dir, device or torch.load(
                checkpoint_path, map_location="cpu",
                weights_only=False)["config"]["train"]["device"],
            gate=args.gate, eval_overrides=calibration)
        if calibration and "residual_coefficient" in calibration:
            print(f"calibration applied: s = clip({calibration['residual_coefficient']}"
                  f" ||r||^-{calibration['residual_power']}, 0, "
                  f"{model.residual_scale_max})")

        genes = None
        if args.infer_top_gene:
            from src.eval.conditions import scdfm_eval_genes
            genes = scdfm_eval_genes(data, fold, args.infer_top_gene)
            print(f"scoring on {len(genes):,} scanpy-HVG genes of the test subset")

        rng = np.random.default_rng(config["eval"]["seed"])
        print("transporting control cells for every test condition ...")
        predictor = None
        if args.baseline == "control":
            predictor = lambda cells, condition: cells
        elif args.baseline == "additive":
            control_mean = stats.mean[data.control_condition]

            def predictor(cells, condition):
                singles = [stats.single_of(g) for g in data.naming.genes(condition)]
                if not all(stats.has(s) for s in singles):
                    return None
                shift = sum(stats.mean[s] - control_mean for s in singles)
                # Floored at zero because cell-eval refuses negative log1p values; the
                # shift itself is the naive additive baseline of the published tables.
                return np.maximum(cells + shift[None, :], 0.0).astype(np.float32)
        only = None
        if args.group in ("single", "double"):
            from src.eval.conditions import condition_groups
            groups = condition_groups(data, stats, fold, config["split"]["method"])
            only = groups["test doubles" if args.group == "double" else "test singles"]
            print(f"exporting the {len(only)} held-out {args.group} conditions only")
        paths = export(model, data, fold, config, export_dir, rng,
                       args.max_cells, genes, predictor, args.pred_cells, only)
        print(f"  wrote {paths['pred']} and {paths['real']}  "
              f"({paths['n_cells']} cells, {paths['n_conditions']} conditions, "
              f"{paths['n_genes']} genes)")

        if args.export_only:
            return

    print(f"\nscoring with cell-eval (profile={args.profile}) ...")
    completed = run_scorer(
        interpreter, out_dir,
        [os.path.abspath(paths["pred"]), os.path.abspath(paths["real"]),
         os.path.abspath(out_dir), args.profile, CONTROL_LABEL, PERT_COL,
         str(args.threads)],
        args.shm_dir)
    print(completed.stdout)
    if completed.returncode != 0:
        print(completed.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"cell-eval failed (exit {completed.returncode})")

    with open(os.path.join(args.run_dir, "celleval_summary.json"), "w") as handle:
        json.dump({"profile": args.profile, "outdir": out_dir}, handle, indent=2)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
