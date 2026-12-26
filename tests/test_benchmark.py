"""`pidsmaker benchmark` (pidsmaker/benchmark/): specs, the coordinate search, the runner (resume,
plans, shards, run_n_times), the bundles of the best configs, the leaderboard, and the score
distribution figure. The pipeline is replaced by a small script that writes what it writes."""

import json
import os
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pidsmaker.benchmark import runner as runner_mod
from pidsmaker.benchmark.spec import (
    SpecError,
    config_args,
    config_name,
    load_spec,
    rank_key,
    stage_candidates,
)

pytestmark = pytest.mark.no_database

DEFAULTS = {"training.lr": 0.0001, "training.node_hid_dim": 128, "training.node_out_dim": 128}

# Stands for `python -m pidsmaker.cli <model> <dataset> --artifact_dir=... --metrics_file=... <args>`:
# adp_score peaks at lr=0.001 and node_hid_dim=64; writes weights, scores, a figure and the
# metrics file (with the paths of the outputs of each run) as the pipeline does
FAKE_PIPELINE = textwrap.dedent('''
    import json, math, os, sys, time
    import pandas as pd, torch
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    args = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    lr = float(args.get("training.lr", 1e-4)); hid = int(args.get("training.node_hid_dim", 128))
    n = int(args.get("experiment.uncertainty.deep_ensemble.iterations", 1)) if "experiment" in args else 1
    if args.get("fail_on") and args["fail_on"] in sys.argv[1]:
        sys.exit(3)
    art = args["artifact_dir"]
    base = 1 - abs(math.log10(lr) + 3) / 4 - abs(math.log2(hid / 64)) / 10
    runs, paths = [], []
    for i in range(n):
        tag = f"{lr}_{hid}_{i}"
        models = os.path.join(art, "training", "training", "a" * 8 + tag, "trained_models")
        evald = os.path.join(art, "evaluation", "evaluation", "b" * 8 + tag, "precision_recall_dir")
        os.makedirs(os.path.join(models, "model_epoch_2"), exist_ok=True)
        os.makedirs(evald, exist_ok=True)
        torch.save({"w": torch.ones(2)}, os.path.join(models, "model_epoch_2", "state_dict.pkl"))
        open(os.path.join(evald, "distribution_model_epoch_2.svg"), "w").write("<svg xmlns='http://www.w3.org/2000/svg'/>")
        torch.save(pd.DataFrame({"srcnode": [1, 2], "dstnode": [2, 3], "loss": [0.1, 0.9]}),
                   os.path.join(evald, "edge_scores_model_epoch_2.pkl"))
        torch.save({"pred_scores": [0.1, 0.9], "y_preds": [0, 1], "y_truth": [0, 1], "nodes": [5, 7],
                    "node2attacks": {7: {0}}}, os.path.join(evald, "scores_model_epoch_2.pkl"))
        # bulky artifacts, deleted by the prune
        big = os.path.join(art, "construction", "construction", "c" * 8, "nx")
        os.makedirs(big, exist_ok=True)
        open(os.path.join(big, "graph.pkl"), "w").write("x" * 100)
        config = os.path.join(os.path.dirname(os.path.dirname(evald)), "run_config.yml")
        open(config, "w").write("training:\\n  lr: %s\\n" % lr)
        runs.append({"adp_score": base - i * 0.01, "discrimination": 0.5, "auc": 0.9, "epoch": 2})
        paths.append({"trained_models": models, "featurization_models": None, "evaluation": evald,
                      "config": config, "seeds": {"training": i}})
    if n > 1:
        vals = [r["adp_score"] for r in runs]
        mean = sum(vals) / n
        metrics = {"adp_score_mean": mean, "adp_score_std": 0.01, "discrimination_mean": 0.5,
                   "discrimination_std": 0.0, "auc_mean": 0.9, "epoch_mean": 2, "n_runs": n, "runs": runs}
    else:
        metrics = {**runs[0], "n_runs": 1}
    metrics["paths"] = paths
    json.dump(metrics, open(args["metrics_file"], "w"))
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_pipeline.py"
    script.write_text(FAKE_PIPELINE)

    def command(self, job, art_dir, result_file, args):
        cmd = [sys.executable, str(script), f"{job['system']}:{job['dataset']}", f"--artifact_dir={art_dir}",
               f"--metrics_file={result_file}", *args]
        return cmd + runner_mod.run_n_times_args(job["n_runs"])

    monkeypatch.setattr(runner_mod.Runner, "command", command)
    monkeypatch.setattr(runner_mod, "resolve_values",
                        lambda model, dataset, args, keys: {k: DEFAULTS.get(k) for k in keys})
    monkeypatch.setattr(runner_mod, "environment", lambda: {"pidsmaker": "test", "commit": "abc1234"})
    return tmp_path


def write_spec(tmp_path, text, name="spec.yml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return str(p)


SPEC = """
    datasets: [CADETS_E3, THEIA_E3]
    search:
      training.lr: [1, 0.1, 10]
      training.node_hid_dim: [0.5, 2]
    systems:
      velox: {}
      fixed:
        model: velox
        name: Fixed velox
        search: none
        dataset_args:
          THEIA_E3: [--training.lr=0.01]
"""


def run(tmp_path, spec_file, out="out", **kw):
    spec, jobs = runner_mod.load_spec_and_jobs(spec_file, **{k: kw.pop(k) for k in list(kw)
                                                            if k in ("run_n_times", "tuned", "systems", "datasets", "metric")})
    out = str(tmp_path / out)
    runner_mod.write_out(out, spec, jobs)
    logs = []
    r = runner_mod.Runner(out, kw.pop("only", jobs), log=logs.append, gpus=None, **kw)
    failures = r.run()
    return out, jobs, logs, failures


# ------------------------------------------------------------------------------------- specs


def test_spec_defaults_and_validation(tmp_path):
    spec = load_spec(write_spec(tmp_path, SPEC))
    assert spec["metric"] == "adp_score" and spec["run_n_times"] == 1
    assert spec["systems"]["velox"]["search"] == {"training.lr": ("factors", [1, 0.1, 10]),
                                                  "training.node_hid_dim": ("factors", [0.5, 2])}
    assert spec["systems"]["fixed"]["search"] == {} and spec["systems"]["fixed"]["model"] == "velox"
    assert spec["systems"]["fixed"]["dataset_args"]["THEIA_E3"] == ["--training.lr=0.01"]

    for bad in ("datasets: [A]\nsystems: {x: {foo: 1}}\n", "systems: {x: {}}\n",
                "datasets: [A]\nsystems: {x: {}}\nrun_n_times: 0\n", "datasets: [A]\nsearch: {training.lr: []}\nsystems: [x]\n",
                "datasets: [A\n", "datasets: [A]\nsystems: [x]\nversion: 0\n", "datasets: [A]\nsystems: [x]\nversion: v1\n"):
        with pytest.raises(SpecError):
            load_spec(write_spec(tmp_path, bad, "bad.yml"))


def test_shipped_specs_load():
    spec = load_spec("leaderboard")
    assert len(spec["systems"]) == 18 and len(spec["datasets"]) == 9
    assert spec["systems"]["argus"]["args"] == ["--batching.edge_features=edge_type"]
    assert spec["version"] == 2  # v2: the ClearScope jobs on version 2 of their datasets
    assert load_spec("example")["systems"]


def test_unset_variable_is_an_error_only_for_the_selected_systems(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_TEST_WEIGHTS", raising=False)
    f = write_spec(tmp_path, """
        datasets: [CADETS_E3]
        systems:
          velox: {}
          spider: {model: pretrained_velox, args: ["--featurization.pretrained.weights_path=${BENCH_TEST_WEIGHTS}"]}
    """)
    with pytest.raises(SpecError, match="BENCH_TEST_WEIGHTS"):
        runner_mod.load_spec_and_jobs(f)
    _, jobs = runner_mod.load_spec_and_jobs(f, systems=["velox"])
    assert [j["id"] for j in jobs] == ["velox__CADETS_E3"]
    monkeypatch.setenv("BENCH_TEST_WEIGHTS", "/w")
    _, jobs = runner_mod.load_spec_and_jobs(f)
    assert jobs[1]["extra"] == ["--featurization.pretrained.weights_path=/w"]


# ------------------------------------------------------------------------------------- search


def test_search_candidates_names_and_args():
    search = {"training.lr": ("factors", [1, 0.1, 10]), "training.node_hid_dim": ("factors", [0.5, 2])}
    follow = {"training.node_out_dim": "training.node_hid_dim"}
    best = {"training.lr": 0.0001, "training.node_hid_dim": 128}
    stage1 = stage_candidates(search, DEFAULTS, best, 0)
    assert [c["training.lr"] for c in stage1] == [0.0001, 1e-05, 0.001]
    stage2 = stage_candidates(search, DEFAULTS, {**best, "training.lr": 0.001}, 1)
    assert [(c["training.lr"], c["training.node_hid_dim"]) for c in stage2] == [(0.001, 64), (0.001, 256)]
    assert config_name(stage2[0], list(search)) == "lr0.001_h64"
    # node_out_dim follows node_hid_dim when they are equal by default
    assert config_args(stage2[0], DEFAULTS, follow) == [
        "--training.lr=0.001", "--training.node_hid_dim=64", "--training.node_out_dim=64"]
    assert "--training.node_out_dim=64" not in config_args(stage2[0], {**DEFAULTS, "training.node_out_dim": 3}, follow)
    absolute = {"training.lr": ("values", [0.5])}
    assert stage_candidates(absolute, DEFAULTS, {"training.lr": 0.0001}, 0) == [{"training.lr": 0.5}]


def test_rank_key_ties_and_missing():
    a = rank_key({"adp_score": 0.5, "discrimination": 0.1}, "adp_score", "discrimination", False)
    b = rank_key({"adp_score": 0.5, "discrimination": 0.2}, "adp_score", "discrimination", False)
    c = rank_key({"adp_score": 0.5, "discrimination": 0.2}, "adp_score", "discrimination", True)
    nan = rank_key({"adp_score": float("nan")}, "adp_score", "discrimination", True)
    assert nan < a < b < c


# ------------------------------------------------------------------------------------- runner


def test_run_search_bundle_resume_and_replan(fake):
    spec_file = write_spec(fake, SPEC)
    out, jobs, logs, failures = run(fake, spec_file)
    assert not failures
    s = json.load(open(os.path.join(out, "runs", "velox__CADETS_E3", "summary.json")))
    # stage 1: 3 lrs; stage 2: 2 widths at the best lr
    assert [c["name"] for c in s["configs"]] == ["lr0.0001_h128", "lr1e-05_h128", "lr0.001_h128",
                                                 "lr0.001_h64", "lr0.001_h256"]
    assert s["best"] == "lr0.001_h64" and s["default"] == "lr0.0001_h128"
    assert s["configs"][3]["args"] == ["--training.lr=0.001", "--training.node_hid_dim=64",
                                       "--training.node_out_dim=64"]
    assert os.path.exists(os.path.join(out, "collected", "velox__CADETS_E3.json"))
    fixed = json.load(open(os.path.join(out, "runs", "fixed__THEIA_E3", "summary.json")))
    assert [c["name"] for c in fixed["configs"]] == ["default"]
    assert fixed["configs"][0]["args"] == ["--training.lr=0.01"]

    # Bundle of the best config: weights as --from_weights reads them, config, scores, figure, card
    b = os.path.join(out, "best", "CADETS_E3", "velox")
    for f in ("weights/state_dict.pkl", "config.yml", "distribution.svg", "metrics.json", "meta.json",
              "command.txt", "README.md", "scores/edge_scores.parquet", "scores/node_scores.parquet"):
        assert os.path.exists(os.path.join(b, f)), f
    meta = json.load(open(os.path.join(b, "meta.json")))
    assert meta["config"] == "lr0.001_h64" and meta["environment"]["commit"] == "abc1234"
    assert meta["command"].startswith("pidsmaker velox CADETS_E3 --training.lr=0.001")
    import pandas as pd

    nodes = pd.read_parquet(os.path.join(b, "scores", "node_scores.parquet"))
    assert nodes["attack"].tolist() == [-1, 0]
    # Pruned artifacts: models and evaluation outputs kept, graphs deleted
    art = os.path.join(out, "runs", "velox__CADETS_E3", "artifacts")
    assert not os.path.exists(os.path.join(art, "construction"))
    assert any("state_dict.pkl" in fs for _, _, fs in os.walk(os.path.join(art, "training")))

    # Resume: nothing runs again
    _, _, logs2, _ = run(fake, spec_file)
    assert not any(" ok" in m for m in logs2)
    # A changed plan (args of a system) runs its jobs again, and reuses nothing of the old args
    spec2 = SPEC.replace("velox: {}", "velox: {args: [--training.num_epochs=3]}")
    out, _, logs3, _ = run(fake, write_spec(fake, spec2))
    ran = {m.split()[0] for m in logs3 if m.startswith("  ")}
    assert ran == {"velox__CADETS_E3", "velox__THEIA_E3"}


def test_failed_configs_and_shards(fake):
    spec_file = write_spec(fake, SPEC.replace("velox: {}", "velox: {args: [--fail_on=THEIA_E3]}"))
    spec, jobs = runner_mod.load_spec_and_jobs(spec_file)
    assert [j["id"] for j in runner_mod.shard(jobs, "1/2")] == ["velox__CADETS_E3", "fixed__CADETS_E3"]
    assert [j["id"] for j in runner_mod.shard(jobs, "2/2")] == ["velox__THEIA_E3", "fixed__THEIA_E3"]
    with pytest.raises(ValueError):
        runner_mod.shard(jobs, "3/2")
    # With costs, the shards get about the same hours, each in the order of the spec
    costs = {"velox__CADETS_E3": 10, "velox__THEIA_E3": 1, "fixed__CADETS_E3": 2}  # fixed__THEIA_E3: median (2)
    parts = [[j["id"] for j in runner_mod.shard(jobs, f"{i}/2", costs)] for i in (1, 2)]
    assert parts == [["velox__CADETS_E3"], ["velox__THEIA_E3", "fixed__CADETS_E3", "fixed__THEIA_E3"]]
    with open(os.path.join(os.path.dirname(spec_file), "costs.json"), "w") as f:
        json.dump(costs, f)
    with open(spec_file, "a") as f:
        f.write("costs: costs.json\n")
    assert runner_mod.load_spec_and_jobs(spec_file)[0]["costs"] == {k: float(v) for k, v in costs.items()}
    out, _, _, failures = run(fake, spec_file, only=runner_mod.shard(jobs, "2/2"))
    s = json.load(open(os.path.join(out, "runs", "velox__THEIA_E3", "summary.json")))
    assert s["best"] is None and all(c["returncode"] == 3 for c in s["configs"])
    states = runner_mod.job_states(out)
    assert states["velox__THEIA_E3"]["status"] == "done" and states["velox__CADETS_E3"]["status"] == "pending"


def test_merge_shards(fake):
    spec_file = write_spec(fake, SPEC)
    spec, jobs = runner_mod.load_spec_and_jobs(spec_file)
    outs = [run(fake, spec_file, out=f"m{i}", only=runner_mod.shard(jobs, f"{i}/2"))[0] for i in (1, 2)]
    # A W&B run links to files that are gone (the metrics of an artifact, a log in /tmp)
    wb = os.path.join(outs[0], "runs", "velox__CADETS_E3", "wandb", "offline-run-x", "files")
    os.makedirs(wb)
    os.symlink("/nonexistent/method_to_metrics.pkl", os.path.join(wb, "method_to_metrics.pkl"))
    merged = str(fake / "merged")
    assert runner_mod.merge(merged, outs, log=lambda m: None) == 4
    assert os.path.islink(os.path.join(merged, "runs", "velox__CADETS_E3", "wandb", "offline-run-x",
                                       "files", "method_to_metrics.pkl"))
    states = runner_mod.job_states(merged)
    assert all(st["status"] == "done" for st in states.values()) and len(states) == 4
    assert os.path.exists(os.path.join(merged, "best", "THEIA_E3", "velox", "weights", "state_dict.pkl"))
    assert not os.path.exists(os.path.join(merged, "runs", "velox__CADETS_E3", "artifacts"))
    assert runner_mod.merge(merged, outs, log=lambda m: None) == 0  # already merged


def test_merge_machine_specific_args(fake, monkeypatch):
    """A system whose args expand an environment variable (e.g. a path of weights) has another plan
    on each machine: the merged folder keeps each job as its machine ran it, so it counts as done."""
    spec_file = write_spec(fake, SPEC.replace("velox: {}", "velox: {args: ['--featurization.pretrained.weights_path=${PM_TEST_W}']}"))
    outs = []
    for i, path in ((1, "/m1/w"), (2, "/m2/w")):
        monkeypatch.setenv("PM_TEST_W", path)
        spec, jobs = runner_mod.load_spec_and_jobs(spec_file, systems=["velox"])
        outs.append(run(fake, spec_file, out=f"w{i}", systems=["velox"], only=runner_mod.shard(jobs, f"{i}/2"))[0])
    from pidsmaker.benchmark.leaderboard import build

    merged = str(fake / "merged_w")
    assert runner_mod.merge(merged, outs, log=lambda m: None) == 2
    data, _ = build(merged, os.path.join(merged, "leaderboard"), config_dir=os.path.join(merged, "tuned"))
    assert all(data["entries"][f"velox/{d}"]["status"] == "done" for d in ("CADETS_E3", "THEIA_E3"))
    cmd = data["entries"]["velox/CADETS_E3"]["cmd_explicit"]
    assert "--experiment" not in cmd  # a single run


def test_run_n_times_ranks_by_mean(fake):
    out, jobs, _, _ = run(fake, write_spec(fake, SPEC), run_n_times=3, systems=["velox"], datasets=["CADETS_E3"])
    s = json.load(open(os.path.join(out, "runs", "velox__CADETS_E3", "summary.json")))
    assert s["metric"] == "adp_score_mean" and s["n_runs"] == 3 and s["best"] == "lr0.001_h64"
    b = os.path.join(out, "best", "CADETS_E3", "velox")
    assert all(os.path.exists(os.path.join(b, "weights", f"run_{i}", "state_dict.pkl")) for i in (1, 2, 3))
    meta = json.load(open(os.path.join(b, "meta.json")))
    assert meta["score_std"] == 0.01 and "--experiment=run_n_times" in meta["command"]


def test_leaderboard_of_a_benchmark(fake):
    from pidsmaker.benchmark.leaderboard import build, ranking_table

    out, _, _, _ = run(fake, write_spec(fake, SPEC), run_n_times=2)
    data, problems = build(out, os.path.join(out, "leaderboard"), config_dir=os.path.join(out, "tuned"),
                           log=lambda m: None)
    e = data["entries"]["velox/CADETS_E3"]
    assert e["status"] == "done" and e["best"] == "lr0.001_h64" and e["n_runs"] == 2
    assert e["best_metrics"]["adp_score_std"] == 0.01
    assert e["figure"] == "figures/velox/CADETS_E3.svg"
    assert os.path.exists(os.path.join(out, "leaderboard", e["figure"]))
    assert data["systems"][1]["name"] == "Fixed velox" and not data["systems"][1]["tuned"]
    assert data["rank_metric"] == "adp_score"
    tuned = open(os.path.join(out, "tuned", "cadets_e3", "tuned_velox.yml")).read()
    assert "lr: 0.001" in tuned and "node_hid_dim: 64" in tuned
    assert not [p for p in problems if p["kind"] == "tuned_mismatch"]
    assert "Fixed velox" in ranking_table(data)
    data, _ = build(out, os.path.join(out, "lb_auc"), rank_metric="auc", log=lambda m: None)
    assert data["rank_metric"] == "auc" and "auc" in ranking_table(data)


# ------------------------------------------------------------------------------------- outputs


def test_score_distribution_svg():
    from pidsmaker.detection.evaluation_methods.plot import score_distribution_svg

    rng = np.random.default_rng(0)
    scores = np.r_[rng.lognormal(0, 0.5, 5000), [8.0, 9.0, 4.0, np.nan]]
    y = np.r_[np.zeros(5000), [1, 1, 1, 0]]
    att = np.r_[-np.ones(5000), [0, 1, 1, -1]]
    svg = score_distribution_svg(scores, y, att, threshold=5.0, unit="edge")
    root = ET.fromstring(svg)  # well-formed
    text = " ".join(t.text or "" for t in root.iter("{http://www.w3.org/2000/svg}text"))
    assert "Attack 1" in text and "Attack 2" in text and "threshold" in text and "Edge anomaly score" in text
    # More attacks than colors: one series for all of them
    y4, att4 = np.r_[np.zeros(5000), [1, 1, 1, 1]], np.r_[-np.ones(5000), [0, 1, 2, 4]]
    assert "Attack (all)" in score_distribution_svg(np.r_[scores[:-1], 7.0], y4, att4)
    # No malicious item, constant scores
    ET.fromstring(score_distribution_svg(np.ones(10), np.zeros(10), None))


def test_metrics_file(tmp_path):
    from types import SimpleNamespace

    from pidsmaker.main import write_metrics_file

    path = tmp_path / "m" / "metrics.json"
    cfg = SimpleNamespace(_metrics_file=str(path))
    write_metrics_file(cfg, {"adp_score": np.float32(0.5), "auc": float("nan"), "img": object(), "tps": "[1]"},
                       n_runs=1)
    assert json.load(open(path)) == {"adp_score": 0.5, "auc": None, "tps": "[1]", "n_runs": 1}
    write_metrics_file(SimpleNamespace(_metrics_file=None), {"a": 1})  # no file: nothing


def test_upload_index_and_dry_run(fake):
    from pidsmaker.benchmark.upload import index_readme, upload

    out, _, _, _ = run(fake, write_spec(fake, SPEC), systems=["velox"], datasets=["CADETS_E3"])
    logs = []
    assert upload(out, "user/bench", dry_run=True, log=logs.append) is None
    readme = open(os.path.join(out, "best", "README.md")).read()
    assert "CADETS_E3/velox" in readme and "abc1234" in readme
    assert "user/bench" in index_readme([], "user/bench")
    assert not os.path.exists(os.path.join(out, "hf.json"))


def test_versioned_leaderboard(fake):
    """A version puts the page data in <out>/v<n>/, listed in versions.json (latest first), and
    the weights of each result in the folder v<n>/ of the repository."""
    from pidsmaker.benchmark.leaderboard import build

    out, _, _, _ = run(fake, write_spec(fake, SPEC), systems=["velox"], datasets=["CADETS_E3"])
    with open(os.path.join(out, "hf.json"), "w") as f:
        json.dump({"repo": "user/bench", "revision": "main", "path": "v2", "url": "https://huggingface.co/user/bench",
                   "models": ["CADETS_E3/velox"]}, f)
    site = os.path.join(out, "site")
    for version in (1, 2):
        data, _ = build(out, site, version=version, log=lambda m: None)
        assert os.path.exists(os.path.join(site, f"v{version}", "leaderboard.json"))
    assert not os.path.exists(os.path.join(site, "leaderboard.json"))
    index = json.load(open(os.path.join(site, "versions.json")))
    assert index["latest"] == "v2" and [v["id"] for v in index["versions"]] == ["v2", "v1"]
    assert index["versions"][0]["path"] == "v2/" and index["versions"][0]["status"] == "complete"
    assert data["meta"]["version"] == "v2"
    assert data["meta"]["weights_repo"]["url"] == "https://huggingface.co/user/bench/tree/main/v2"
    e = data["entries"]["velox/CADETS_E3"]
    assert e["weights"] == "https://huggingface.co/user/bench/tree/main/v2/CADETS_E3/velox"
    assert "machine" not in e
    # A spec that is not shipped has no version: the files stay in <out>
    data, _ = build(out, os.path.join(out, "flat"), log=lambda m: None)
    assert data["meta"]["version"] is None and os.path.exists(os.path.join(out, "flat", "leaderboard.json"))


def test_published_files_have_no_paths_of_the_machines(tmp_path):
    from pidsmaker.benchmark.upload import scrub, scrub_text

    text = textwrap.dedent("""\
        database:
          datasets_dir: /data1/alice/datasets/parquet
        _task_path: /data1/alice/bench/out/runs/velox__THEIA_E3/artifacts/training/abc/
        _ground_truth_dir: /home/alice/src/PIDSMaker/ground_truth/orthrus/
        featurization:
          pretrained:
            weights_path: /scratch/alice/spider/weights
        other: /home/alice/notes.txt
        relative: config/tuned_baselines/theia_e3/tuned_velox.yml
        """)
    out = scrub_text(text)
    assert "alice" not in out
    assert "datasets_dir: <datasets_dir>" in out and "weights_path: <weights dir>" in out
    assert "_task_path: <artifact_dir>/training/abc/" in out
    assert "_ground_truth_dir: <pidsmaker>/ground_truth/orthrus/" in out
    assert "other: /home/<user>/notes.txt" in out and "relative: config/tuned_baselines" in out
    cmd = "pidsmaker pretrained_velox THEIA_E3 --featurization.pretrained.weights_path=/data1/alice/w --tuned"
    assert scrub_text(cmd) == "pidsmaker pretrained_velox THEIA_E3 --featurization.pretrained.weights_path=<weights dir> --tuned"
    assert scrub_text(out) == out  # idempotent
    bundle = tmp_path / "best" / "THEIA_E3" / "velox"
    bundle.mkdir(parents=True)
    (bundle / "config.yml").write_text(text)
    (bundle / "meta.json").write_text(json.dumps({"scores": "/data1/alice/bench/out/runs/j/artifacts/s.parquet"}))
    scrub(str(tmp_path / "best"), log=lambda m: None)
    assert "alice" not in (bundle / "config.yml").read_text() and "alice" not in (bundle / "meta.json").read_text()
    assert json.loads((bundle / "meta.json").read_text())["scores"] == "<artifact_dir>/s.parquet"


def test_from_weights_loads_the_featurization_models(tmp_path):
    from types import SimpleNamespace

    from pidsmaker.tasks.featurization import load_featurization_weights

    weights = tmp_path / "weights"
    (weights / "featurization").mkdir(parents=True)
    (weights / "featurization" / "doc2vec_model.model").write_text("m")
    model_dir = tmp_path / "artifacts" / "stored_models"
    cfg = SimpleNamespace(_from_weights=True, _from_weights_path=str(weights),
                          featurization=SimpleNamespace(_model_dir=str(model_dir)))
    assert load_featurization_weights(cfg)
    assert (model_dir / "doc2vec_model.model").read_text() == "m"
    cfg._from_weights_path = str(tmp_path / "none")  # no featurization folder: trained as usual
    assert not load_featurization_weights(cfg)
    cfg._from_weights = False
    assert not load_featurization_weights(cfg)


def test_wandb_runs_and_links(fake):
    from pidsmaker.benchmark.leaderboard import build

    out, _, _, _ = run(fake, write_spec(fake, SPEC), systems=["velox"], datasets=["CADETS_E3"],
                       wandb_project="my-team/leaderboard")
    cfg_dir = os.path.join(out, "runs", "velox__CADETS_E3", "lr0.001_h64")
    cmd = open(os.path.join(cfg_dir, "cmd.txt")).read()
    assert "--wandb --project=leaderboard --exp=velox__CADETS_E3/lr0.001_h64" in cmd
    assert "--tags=velox,CADETS_E3" in cmd
    info = json.load(open(os.path.join(cfg_dir, "info.json")))
    assert info["wandb"]["entity"] == "my-team" and info["wandb"]["mode"] == "offline" and len(info["wandb"]["id"]) == 16
    # No offline run was logged by the fake pipeline: nothing to upload, no API call
    logs = []
    record = runner_mod.sync_wandb(out, log=logs.append)
    assert record["runs"] == {} and any("no offline run" in m for m in logs)
    # The leaderboard links the run of the best config
    with open(os.path.join(out, "wandb.json"), "w") as f:
        json.dump({"entity": "my-team", "project": "leaderboard", "url": "https://wandb.ai/my-team/leaderboard",
                   "runs": {"velox__CADETS_E3": {"lr0.001_h64": "https://wandb.ai/x/runs/1"}}}, f)
    data, _ = build(out, os.path.join(out, "lb"), log=lambda m: None)
    assert data["entries"]["velox/CADETS_E3"]["wandb"] == "https://wandb.ai/x/runs/1"
    assert data["meta"]["wandb"]["project"] == "my-team/leaderboard"


def test_tuned_files_keep_numbers_in_scientific_notation():
    import yaml

    from pidsmaker.benchmark.leaderboard import dump_yaml, extra_overrides

    ov = extra_overrides(["--training.lr=1e-05", "--training.node_hid_dim=64", "--a.b=edge_type", "--a.c=1e5x"])
    assert ov == {"training": {"lr": 1e-05, "node_hid_dim": 64}, "a": {"b": "edge_type", "c": "1e5x"}}
    assert yaml.safe_load(dump_yaml(ov))["training"]["lr"] == 1e-05


def _offline_run(parent, run_id="abc123"):
    """An offline W&B run logged on the machine gpu-node7 by alice, with a record split over
    several blocks of the .wandb file."""
    from wandb.proto import wandb_internal_pb2 as pb

    from pidsmaker.benchmark import wandb_clean

    run_dir = parent / f"offline-run-20260101_000000-{run_id}"
    (run_dir / "files" / "media").mkdir(parents=True)
    records = []
    r = pb.Record()
    r.run.run_id, r.run.host, r.run.project = run_id, "gpu-node7", "leaderboard"
    r.run.tags.extend(["velox", "/home/alice/specs/leaderboard.yml"])
    records.append(r.SerializeToString())
    r = pb.Record()
    item = r.config.update.add()
    item.key, item.value_json = "artifact_dir", json.dumps("/data1/alice/bench/out/runs/j/artifacts/")
    records.append(r.SerializeToString())
    r = pb.Record()
    r.output_raw.line = "Saved to /home/alice/x on gpu-node7.cs.example.org\n" * 2000  # ~100 KB: 4 blocks
    records.append(r.SerializeToString())
    r = pb.Record()
    item = r.history.item.add()
    item.key, item.value_json = "adp", "0.75"
    records.append(r.SerializeToString())
    wandb_clean.write_records(str(run_dir / f"run-{run_id}.wandb"), records)
    files = run_dir / "files"
    (files / "wandb-metadata.json").write_text(json.dumps(
        {"host": "gpu-node7", "username": "alice", "executable": "/home/alice/env/bin/python"}))
    (files / "wandb-summary.json").write_text(json.dumps({"adp": 0.75, "scores": "/data1/alice/bench/s.svg"}))
    (files / "output.log").write_text("Run on gpu-node7 by alice in /data1/alice/bench\n")
    (files / "media" / "scores.pkl").write_bytes(b"\x80\x04/data1/alice/bench/s.parquet")
    (files / "media" / "plot.png").write_bytes(b"\x89PNG\x00\x01")
    (files / "media" / "weights.pt").symlink_to(parent / "missing.pt")
    return run_dir, records


def test_wandb_runs_are_copied_without_the_names_of_the_machine(tmp_path):
    from wandb.proto import wandb_internal_pb2 as pb

    from pidsmaker.benchmark import wandb_clean

    run_dir, records = _offline_run(tmp_path)
    log = run_dir / "run-abc123.wandb"
    assert wandb_clean.read_records(str(log)) == records
    data = log.read_bytes()
    assert len(data) > 3 * wandb_clean.BLOCK
    wandb_clean.write_records(str(tmp_path / "again.wandb"), records)
    assert (tmp_path / "again.wandb").read_bytes() == data
    # A record cut by the end of the file (a run still logging) is left out
    (tmp_path / "cut.wandb").write_bytes(data[:2 * wandb_clean.BLOCK])
    assert wandb_clean.read_records(str(tmp_path / "cut.wandb")) == records[:2]

    copy = wandb_clean.clean_offline_run(str(run_dir), str(tmp_path / "clean"))
    assert os.path.basename(copy) == run_dir.name
    cleaned = wandb_clean.read_records(os.path.join(copy, "run-abc123.wandb"))
    assert len(cleaned) == len(records) and cleaned[3] == records[3]  # unchanged records are kept as is
    text = b"".join(cleaned).decode("utf-8", "replace")
    for name in ("alice", "gpu-node7", "example.org"):
        assert name not in text
    rec = pb.Record()
    rec.ParseFromString(cleaned[0])
    assert rec.run.host == "<host>" and rec.run.run_id == "abc123" and rec.run.tags[0] == "velox"
    rec.ParseFromString(cleaned[1])
    assert json.loads(rec.config.update[0].value_json).startswith("<artifact_dir>")
    files = os.path.join(copy, "files")
    for f in ("wandb-metadata.json", "wandb-summary.json", "output.log"):
        content = open(os.path.join(files, f)).read()
        assert "alice" not in content and "gpu-node7" not in content
    assert json.load(open(os.path.join(files, "wandb-summary.json")))["adp"] == 0.75
    assert sorted(os.listdir(os.path.join(files, "media"))) == ["plot.png"]  # no pickle with paths, no link
    summary = wandb_clean.clean_summary({"adp": 0.5, "dir": "/home/alice/x", "on": "gpu-node7"}, str(run_dir))
    assert summary["adp"] == 0.5 and "alice" not in summary["dir"] and summary["on"] == "<host>"


def test_wandb_sync_uploads_a_clean_copy_of_each_run(fake, monkeypatch):
    import wandb

    out, _, _, _ = run(fake, write_spec(fake, SPEC), systems=["velox"], datasets=["CADETS_E3"],
                       wandb_project="my-team/leaderboard")
    cfg_dir = os.path.join(out, "runs", "velox__CADETS_E3", "lr0.001_h64")
    run_id = json.load(open(os.path.join(cfg_dir, "info.json")))["wandb"]["id"]
    (Path(cfg_dir) / "wandb").mkdir()
    run_dir, _ = _offline_run(Path(cfg_dir) / "wandb", run_id)
    uploaded = []

    def fake_run(cmd, **kw):
        src = cmd[cmd.index("sync") + 1]
        text = open(os.path.join(src, f"run-{run_id}.wandb"), "rb").read()
        uploaded.append((cmd, b"alice" in text))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    class FakeRun:
        def __init__(self):
            self.tags, self.summary, self.updates = [], {}, 0

        def update(self):
            self.updates += 1

    server = {}

    class FakeApi:
        default_entity = "my-team"

        def __init__(self, timeout=None):
            pass

        def run(self, path):
            return server.setdefault(path, FakeRun())

    monkeypatch.setattr(runner_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(wandb, "Api", FakeApi)
    record = runner_mod.sync_wandb(out, version=1, log=lambda m: None)
    assert len(uploaded) == 1 and not uploaded[0][1]  # a clean copy
    cmd = uploaded[0][0]
    assert cmd[cmd.index("--project") + 1] == "leaderboard" and cmd[cmd.index("--entity") + 1] == "my-team"
    assert os.path.exists(run_dir / f"run-{run_id}.wandb.synced")
    tagged = server[f"my-team/leaderboard/{run_id}"]
    assert "v1" in tagged.tags and tagged.summary == {"adp": 0.75, "scores": tagged.summary["scores"]}
    assert "alice" not in tagged.summary["scores"]
    assert record["runs"]["velox__CADETS_E3"]["lr0.001_h64"].endswith(f"/leaderboard/runs/{run_id}")
    # Run again: nothing to upload or tag; --again into another project: both again
    runner_mod.sync_wandb(out, version=1, log=lambda m: None)
    assert len(uploaded) == 1 and tagged.updates == 1
    record = runner_mod.sync_wandb(out, version=1, log=lambda m: None, project="other", again=True)
    assert len(uploaded) == 2 and uploaded[1][0][uploaded[1][0].index("--project") + 1] == "other"
    assert f"my-team/other/{run_id}" in server and record["project"] == "other"
    # As logged, with --keep_paths
    runner_mod.sync_wandb(out, version=1, log=lambda m: None, again=True, keep_paths=True)
    assert uploaded[2][1]


def test_rcaid_kmeans_medians_are_saved_with_the_weights():
    import torch

    from pidsmaker.objectives.predict_process_tag import ProcessTagPrediction

    def make():
        return ProcessTagPrediction(torch.nn.Linear(4, 3), node_classes=[0, 1], num_known=2,
                                    balanced_loss=False, detection="kmeans", k_values=(2, 3))

    trained = make()
    trained._sample_train_embeddings(torch.randn(200, 4, generator=torch.Generator().manual_seed(0)))
    state = trained.state_dict()
    loaded = make()  # never trained: no training embeddings
    loaded.load_state_dict(state)
    assert torch.equal(loaded._cluster_medians(torch.device("cpu")), trained._cluster_medians(torch.device("cpu")))


def test_flash_node_embeddings_are_the_same_with_several_processes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gensim.models import Word2Vec

    from pidsmaker.featurization.feat_inference_methods import feat_inference_flash as flash

    words = [f"w{i}" for i in range(50)]
    rng = np.random.default_rng(0)
    corpus = [list(rng.choice(words, 8)) for _ in range(200)]
    Word2Vec(corpus, vector_size=8, min_count=1, workers=1, seed=0, epochs=2).save(
        str(tmp_path / "word2vec_model_final.model"))
    node2corpus = {i: list(rng.choice(words + ["oov"], rng.integers(0, 30))) for i in range(12000)}
    monkeypatch.setattr(flash, "get_node2corpus", lambda cfg, splits: node2corpus)
    cfg = SimpleNamespace(featurization=SimpleNamespace(_model_dir=str(tmp_path), emb_dim=8), _num_workers=1)
    one = flash.main(cfg)
    cfg._num_workers = 4
    four = flash.main(cfg)
    assert list(one) == list(four) == list(node2corpus)
    assert all(np.array_equal(one[k], four[k]) for k in one)


def test_encoder_states_are_saved_with_the_weights():
    import torch

    from pidsmaker.encoders.gru import GRU
    from pidsmaker.encoders.textrcnn import TextRCNN

    rcnn = TextRCNN(emb_dim=4, hid_dim=3, num_layers=1, sequence_length=2)
    rcnn.history = [torch.randn(1, 4), torch.randn(1, 4)]
    loaded = TextRCNN(emb_dim=4, hid_dim=3, num_layers=1, sequence_length=2)
    loaded.load_state_dict(rcnn.state_dict())
    assert len(loaded.history) == 2 and all(torch.equal(a, b) for a, b in zip(loaded.history, rcnn.history))

    gru = GRU(4, 4, device="cpu")
    gru.hidden = torch.randn(1, 4)
    loaded = GRU(4, 4, device="cpu")
    loaded.load_state_dict(gru.state_dict())
    assert torch.equal(loaded.hidden, gru.hidden)


def test_prune_artifacts_with_links(tmp_path):
    """The links between tasks (e.g. transformation -> construction graphs) do not break the
    pruning, whichever of the link and its target is pruned first."""
    art = tmp_path / "artifacts"
    graphs = art / "construction" / "h1" / "nx"
    graphs.mkdir(parents=True)
    (graphs / "graph.pkl").write_bytes(b"x" * 100)
    tr = art / "transformation" / "h2"
    tr.mkdir(parents=True)
    os.symlink(graphs, tr / "nx")               # link to a folder
    os.symlink(graphs / "gone.pkl", tr / "old")  # already broken
    models = art / "training" / "h3" / "trained_models" / "model_epoch_0"
    models.mkdir(parents=True)
    (models / "model.pkl").write_bytes(b"m" * 10)
    runner_mod.prune_artifacts(str(art))
    assert (models / "model.pkl").exists() and not (art / "construction").exists()
    assert not os.path.lexists(tr / "nx") and not os.path.lexists(tr / "old")
    assert not (art / "transformation").exists()


@pytest.mark.parametrize("restart_from, featurization_changes", [("featurization", True), ("training", False)])
def test_run_n_times_seeds(tmp_path, restart_from, featurization_changes):
    """Run i of `increasing_seed` adds i to the seeds of the restart task and of the tasks after it,
    so that the training seed changes even when the features do not depend on their seed."""
    from pidsmaker.config import get_runtime_required_args, get_yml_cfg
    from pidsmaker.experiments.uncertainty import prepare_for_deep_ensemble

    args, _ = get_runtime_required_args(return_unknown_args=True, args=[
        "lares", "CADETS_E3", "--artifact_dir", str(tmp_path), "--experiment=run_n_times",
        f"--experiment.uncertainty.deep_ensemble.restart_from={restart_from}"])
    cfg = get_yml_cfg(args)
    f0, t0 = cfg.featurization.seed or 0, cfg.training.seed or 0
    _, run2 = prepare_for_deep_ensemble(cfg, 2)
    assert run2.training.seed == t0 + 2
    assert run2.featurization.seed == (f0 + 2 if featurization_changes else cfg.featurization.seed)
    assert (cfg.featurization.seed or 0, cfg.training.seed or 0) == (f0, t0)  # the original is unchanged
    # The benchmark computes the features once and varies the training seed
    assert runner_mod.run_n_times_args(1) == []
    assert "--experiment.uncertainty.deep_ensemble.restart_from=training" in runner_mod.run_n_times_args(5)


def test_bundle_shares_the_featurization_of_its_runs(tmp_path):
    """The runs of a config restart from the training, so they share their featurization: the
    bundle keeps one copy of its models (weights/featurization/) instead of one per run."""
    def bundle(name, same):
        dst = tmp_path / name
        weights = []
        for i in (1, 2, 3):
            f = dst / "weights" / f"run_{i}" / "featurization"
            f.mkdir(parents=True)
            (f / "fasttext.pkl").write_bytes(b"model" if same else bytes([i]))
            (dst / "weights" / f"run_{i}" / "state_dict.pkl").write_bytes(bytes([i]))
            weights += [f"weights/run_{i}/featurization/fasttext.pkl", f"weights/run_{i}/state_dict.pkl"]
        meta = {"system": "nodlink", "model": "nodlink", "dataset": "CADETS_E3", "config": "c", "metric": "adp_score_mean",
                "score": 0.5, "score_std": 0.1, "n_runs": 3, "seeds": [{"training": i} for i in range(3)],
                "epochs": [1, 2, 3], "command": "pidsmaker nodlink CADETS_E3", "date": "d", "weights": weights,
                "environment": {}}
        with open(dst / "meta.json", "w") as fh:
            json.dump(meta, fh)
        return dst

    shared = bundle("shared", same=True)
    assert runner_mod.share_featurization_of_bundle(str(shared))
    assert (shared / "weights" / "featurization" / "fasttext.pkl").read_bytes() == b"model"
    assert not list(shared.glob("weights/run_*/featurization"))
    assert all((shared / "weights" / f"run_{i}" / "state_dict.pkl").exists() for i in (1, 2, 3))
    meta = json.load(open(shared / "meta.json"))
    assert "weights/featurization/fasttext.pkl" in meta["weights"] and len(meta["weights"]) == 4
    assert "$BUNDLE/weights/run_1/. $PIDSMAKER/weights/nodlink/CADETS_E3/" in (shared / "README.md").read_text()
    assert not runner_mod.share_featurization_of_bundle(str(shared))  # already shared

    different = bundle("different", same=False)
    assert not runner_mod.share_featurization_of_bundle(str(different))
    assert len(list(different.glob("weights/run_*/featurization"))) == 3


def test_configs_of_a_stage_run_at_the_same_time(fake, monkeypatch):
    """With free slots, the configs of a stage run together; the first config of a job runs alone
    (it builds the artifacts the others reuse)."""
    monkeypatch.setenv("FAKE_SLEEP", "1.5")
    spec_file = write_spec(fake, SPEC)
    out, _, _, failures = run(fake, spec_file, systems=["velox"], datasets=["CADETS_E3"], parallel=3)
    assert not failures
    summary = json.load(open(os.path.join(out, "runs", "velox__CADETS_E3", "summary.json")))
    spans = [(c["end"] - c["wall_s"], c["end"]) for c in summary["configs"]]
    assert len(spans) == 5 and summary["best"] == "lr0.001_h64"
    first, lrs, widths = spans[0], spans[1:3], spans[3:]

    def overlap(a, b):
        return min(a[1], b[1]) - max(a[0], b[0]) > 0.5

    assert all(s[0] >= first[1] - 0.2 for s in spans[1:])           # the first config alone
    assert overlap(*lrs) and overlap(*widths)                         # each stage together
    assert min(w[0] for w in widths) >= max(l[1] for l in lrs) - 0.2  # stage 2 after stage 1
