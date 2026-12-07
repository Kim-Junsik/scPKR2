"""What scripts/test_queue.py guarantees: the final runs are found under their own tags and
rescored, never retrained, and an arm trains with the final settings plus its overrides.

    python -m pytest tests/test_test_queue.py -v
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import test_queue as tq  # noqa: E402
import val_queue as vq  # noqa: E402

QUEUES = [(g, s) for s in "ab" for g in range(4)]


def jobs(sources="matched", effect=None):
    out = tq.plan({"V": ["train.virtual_weight=1"]}, {"V": {"t1", "t3"}},
                  ["t1", "t2", "t3"], QUEUES)
    for job in out:
        job["effect"], job["pred_cells"], job["sources"] = effect, 128, sources
    return out


def test_the_final_runs_keep_their_tags():
    base = {j["tag"] for j in jobs() if j["arm"] == "base"}
    assert {f"nEp0fm_f{f}_s{s}" for f in range(5) for s in range(3)} <= base
    assert {f"nEp0fm_comb_f{f}_s{s}" for f in range(5) for s in range(3)} <= base
    assert {f"cDfmP_s{s}" for s in range(10)} <= base
    assert len(base) == 40


def test_the_arm_runs_where_asked_with_the_final_settings_plus_its_own():
    all_jobs = jobs()
    arm = [j for j in all_jobs if j["arm"] == "V"]
    assert {j["table"] for j in arm} == {"t1", "t3"} and len(arm) == 25
    for job in arm:
        twin = next(b for b in all_jobs if b["arm"] == "base" and b["table"] == job["table"]
                    and b["seed"] == job["seed"] and b["cache"] == job["cache"])
        assert job["overrides"] == twin["overrides"] + ["train.virtual_weight=1"]


def test_the_settings_are_those_the_final_runs_were_trained_with():
    t1 = next(j for j in jobs() if j["tag"] == "nEp0fm_f2_s1")["overrides"]
    for item in ("split.method=additive", "split.fold=2", "train.seed=1", "train.epochs=250",
                 "model.perturbation_dropout=0", "model.perturbation_knowledge=string",
                 "data.cache_h5ad=assets/norman_scanpy5000_additive_fold2.h5ad"):
        assert item in t1
    t3 = next(j for j in jobs() if j["tag"] == "cDfmP_s7")["overrides"]
    for item in ("train.epochs=2500", "train.pearson_weight=10", "train.discrim_weight=0",
                 "model.perturbation_knowledge=none", "train.seed=7"):
        assert item in t3


def test_base_jobs_come_first_on_every_queue():
    for gpu, slot in QUEUES:
        mine = [j["arm"] for j in jobs() if (j["gpu"], j["slot"]) == (gpu, slot)]
        assert mine == sorted(mine, key=lambda a: a != "base")


def test_table_one_rescores_into_the_folder_its_row_was_read_from():
    job = next(j for j in jobs() if j["tag"] == "nEp0fm_f0_s0")
    text = "\n".join(vq.queue_lines([job], 0, "a", False, {}))
    assert "--group all --sources matched" in text and "--group double" not in text
    assert ".val_scored_all_soft_m" in text


def test_compare_reads_the_runs_as_scored_and_as_rescored():
    text = "\n".join(tq.compare_lines(jobs(effect=1.2), False))
    assert "base='results/runs/nEp0fm_f*_s*' base:1.2m='results/runs/nEp0fm_f*_s*'" in text
    assert "V:1.2m='results/runs/cDfmPV_s?'" in text
    assert "--group single --group-export" in text
    base_only = "\n".join(tq.compare_lines(jobs(), True))
    assert "V:" not in base_only


def test_no_base_trains_the_arm_alone():
    out = tq.plan({"dom": ["model.generator_dominance=true"]}, {}, ["t1"], QUEUES, base=False)
    assert {j["arm"] for j in out} == {"dom"} and len(out) == 15
    assert {j["tag"] for j in out} == {f"nEp0fmdom_f{f}_s{s}" for f in range(5) for s in range(3)}
    assert all(j["overrides"][-1] == "model.generator_dominance=true" for j in out)
    with_base = tq.plan({"dom": ["model.generator_dominance=true"]}, {}, ["t1"], QUEUES)
    assert len(with_base) == 30


def test_the_dom_ensembles_are_made_of_the_dom_runs():
    import ensemble_queue as eq

    out = eq.plan({"t1": "dom"}, 3)
    assert [j["tag"] for j in out] == [f"nEp0fmdomens_f{f}" for f in range(5)]
    assert out[0]["members"] == ["nEp0fmdom_f0_s0", "nEp0fmdom_f0_s1", "nEp0fmdom_f0_s2"]
