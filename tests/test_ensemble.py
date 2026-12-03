"""What a seed ensemble (src/eval/ensemble.py, scripts/ensemble_queue.py) guarantees: the soft
prediction is the members' average, the sample gate draws from their mixture, a scaled
ensemble is the average of the scaled members, load_run returns the ensemble for a manifest
folder, and the queue names ensembles so that no single-run glob ever reads them.

    python -m pytest tests/test_ensemble.py -v
"""

from __future__ import annotations

import fnmatch
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.eval import diagnostics  # noqa: E402
from src.eval.ensemble import EnsembleModel, is_ensemble, members_of, write_manifest  # noqa: E402
from test_generator import build, train_like  # noqa: E402
from test_modulation import N_GENES, control_cells  # noqa: E402

import ensemble_queue as eq  # noqa: E402
import test_queue as tq  # noqa: E402


def members(gate: str = "soft", n: int = 3, overrides: list[str] | None = None, **kwargs):
    out = []
    for k in range(n):
        m = build([f"model.hurdle_gate={gate}"] + (overrides or []), **kwargs)
        torch.manual_seed(100 + k)
        train_like(m, scale=0.5 + 0.5 * k)
        out.append(m)
    return out


def test_soft_is_the_members_average():
    ms = members("soft")
    ens = EnsembleModel(ms).eval()
    x = control_cells()
    with torch.no_grad():
        expected = torch.stack([m.predict(x, [1, 3]) for m in ms]).mean(dim=0)
        assert torch.allclose(ens.predict(x, [1, 3]), expected)
        assert torch.allclose(ens.predict_scaled(x, [1, 3], 1.0), expected)


def test_scaled_members_average_to_the_scaled_average():
    plain = members("soft")
    scaled = members("soft", overrides=["eval.effect_scale=1.2"])
    for p, s in zip(plain, scaled):
        s.load_state_dict(p.state_dict())
    x = control_cells()
    with torch.no_grad():
        mu = torch.stack([p.predict(x, [0]) for p in plain]).mean(dim=0)
        got = EnsembleModel(scaled).predict(x, [0])
        unclipped = torch.stack([s.predict(x, [0]) for s in scaled]).min(dim=0).values > 0
        expected = x + 1.2 * (mu - x)
    assert unclipped.any()
    assert torch.allclose(got[unclipped], expected[unclipped], atol=1e-5)


def test_sample_draws_from_the_mixture():
    torch.manual_seed(3)
    ceiling = torch.full((N_GENES,), 10.0)
    ms = members("sample", ceiling=ceiling)
    soft = members("soft", ceiling=ceiling)
    for m, s in zip(ms, soft):
        s.load_state_dict(m.state_dict())
    x = control_cells()[:1].repeat(6000, 1)
    with torch.no_grad():
        drawn = EnsembleModel(ms).predict(x, [1, 3]).mean(dim=0)
        target = EnsembleModel(soft).predict(x[:1], [1, 3])[0]
    assert torch.allclose(drawn, target, rtol=0.1, atol=0.05)


def test_hard_gate_and_disagreeing_members_are_refused():
    with pytest.raises(ValueError):
        EnsembleModel(members("hard", n=2))
    with pytest.raises(ValueError):
        EnsembleModel(members("soft", n=1) + members("sample", n=1))
    with pytest.raises(ValueError):
        EnsembleModel(members("soft", n=1))


def test_manifest_names_sibling_runs(tmp_path):
    runs = [tmp_path / "nEp0fmV_f0_s0", tmp_path / "nEp0fmV_f0_s1"]
    ens = tmp_path / "nEp0fmVens_f0"
    write_manifest(str(ens), [str(r) for r in runs])
    assert is_ensemble(str(ens)) and not is_ensemble(str(runs[0]))
    assert members_of(str(ens)) == [os.path.abspath(str(r)) for r in runs]


def test_load_run_returns_the_ensemble(tmp_path, monkeypatch):
    ms = members("soft", n=2)
    ens = tmp_path / "nEp0fmVens_f0"
    write_manifest(str(ens), [str(tmp_path / "nEp0fmV_f0_s0"), str(tmp_path / "nEp0fmV_f0_s1")])
    original = diagnostics.load_run
    seen = []

    def fake(run_dir, device="cpu", gate=None, checkpoint_name="checkpoint.pt",
             eval_overrides=None):
        if is_ensemble(run_dir):
            return original(run_dir, device, gate, checkpoint_name, eval_overrides)
        seen.append((os.path.basename(run_dir), gate, eval_overrides))
        config = {"split": {"fold": 0}, "data": {"cache_h5ad": "c.h5ad"}}
        return config, "data", "stats", {"fold": 0}, ms[len(seen) - 1]

    monkeypatch.setattr(diagnostics, "load_run", fake)
    config, data, stats, fold, model = diagnostics.load_run(
        str(ens), "cpu", "soft", eval_overrides={"effect_scale": 1.2})
    assert isinstance(model, EnsembleModel) and len(model.members) == 2
    assert data == "data" and fold == {"fold": 0}
    assert seen == [("nEp0fmV_f0_s0", "soft", {"effect_scale": 1.2}),
                    ("nEp0fmV_f0_s1", "soft", {"effect_scale": 1.2})]


def test_load_run_refuses_members_of_different_folds(tmp_path, monkeypatch):
    ms = members("soft", n=2)
    ens = tmp_path / "x"
    write_manifest(str(ens), [str(tmp_path / "a"), str(tmp_path / "b")])
    original = diagnostics.load_run

    def fake(run_dir, *args, **kwargs):
        if is_ensemble(run_dir):
            return original(run_dir, *args, **kwargs)
        fold = 0 if run_dir.endswith("a") else 1
        return ({"split": {"fold": fold}, "data": {}}, None, None, None,
                ms[fold])

    monkeypatch.setattr(diagnostics, "load_run", fake)
    with pytest.raises(ValueError):
        diagnostics.load_run(str(ens))


def test_plan_names_members_and_ensembles():
    jobs = eq.plan({"t1": "V", "t2": "base", "t3": "base"}, members=3)
    t1 = [j for j in jobs if j["table"] == "t1"]
    assert [j["tag"] for j in t1] == [f"nEp0fmVens_f{f}" for f in range(5)]
    assert t1[2]["members"] == ["nEp0fmV_f2_s0", "nEp0fmV_f2_s1", "nEp0fmV_f2_s2"]
    t2 = [j for j in jobs if j["table"] == "t2"]
    assert t2[0]["tag"] == "nEp0fmens_comb_f0"
    assert t2[0]["members"] == ["nEp0fm_comb_f0_s0", "nEp0fm_comb_f0_s1", "nEp0fm_comb_f0_s2"]
    t3 = [j for j in jobs if j["table"] == "t3"]
    assert [j["members"] for j in t3] == [[f"cDfmP_s{s}" for s in g]
                                          for g in ((0, 1, 2), (3, 4, 5), (6, 7, 8))]
    with pytest.raises(ValueError):
        eq.plan({"t1": "V"}, members=4)


def test_no_single_run_glob_reads_an_ensemble():
    for table, arm in (("t1", "V"), ("t1", "base"), ("t2", "base"), ("t3", "base")):
        for job in eq.plan({table: arm}, members=3):
            path = f"results/runs/{job['tag']}"
            assert fnmatch.fnmatch(path, eq.ensemble_glob(table, arm))
            for other in ("base", "V", "X"):
                assert not fnmatch.fnmatch(path, tq.run_glob(table, other))


def test_scoring_lines_rescale_read_matched_and_never_train():
    job = eq.plan({"t1": "V"}, members=3)[0]
    text = "\n".join(eq.score_lines(job, 2, 1.2, "matched"))
    assert "train.py" not in text
    assert text.count("scripts/run_celleval.py results/runs/nEp0fmVens_f0") == 2
    assert "--effect-scale 1.2 --sources matched" in text
    assert ".val_scored_all_soft_e1p2_m" in text and ".val_scored_all_sample_e1p2_m" in text
    t2 = "\n".join(eq.score_lines(eq.plan({"t2": "base"}, 3)[0], 0, 1.2, "matched"))
    assert "--group single" in t2 and "--group double" in t2


def test_compare_reads_singles_as_scored_and_ensembles_rescaled():
    text = "\n".join(eq.compare_lines({"t1": "V", "t2": "base", "t3": "base"},
                                      {"t1": 1.2, "t2": 1.2}, "matched"))
    assert "V:m='results/runs/nEp0fmV_f*_s*' Vens:1.2m='results/runs/nEp0fmVens_f*'" in text
    assert ("--group single --group-export --device cuda --per-run base:m='results/runs/"
            "nEp0fm_comb_f*_s*' baseens:1.2m='results/runs/nEp0fmens_comb_f*'") in text
    assert "base:m='results/runs/cDfmP_s?' baseens:m='results/runs/cDfmPens_g*'" in text


def test_queue_header_caps_the_threads_of_every_process():
    text = "\n".join(eq.queue_header(2, 0, "a"))
    assert 'export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"' in text
    assert text.index("export OMP_NUM_THREADS") < text.index('if [ ! -x "$CELLEVAL_PY" ]')
