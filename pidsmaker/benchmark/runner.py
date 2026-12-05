"""Runs a benchmark: one job per system and dataset of a spec (see spec.py), each a coordinate
search over the hyperparameters of the system (or one config), on this machine, with several
jobs at a time spread over the GPUs.

Layout of the output folder (the results of `pidsmaker benchmark leaderboard`):

    <out>/spec.yml                       the spec of the benchmark
    <out>/jobs.json                      the jobs (written by every `run`)
    <out>/runs/<job>/<config>/           cmd.txt, run.log, result.json (metrics), info.json
    <out>/runs/<job>/artifacts/          the artifacts of the job, pruned at its end: the models
                                         and evaluation outputs are kept
    <out>/runs/<job>/summary.json        written last: the job is done
    <out>/runs/<job>/RUNNING             while the job runs (host, pid, current config)
    <out>/collected/<job>.json           copy of the summary of each finished job

A config is done when its info.json exists with the same args: a stopped run resumes where it
stopped, and a job whose plan changed (args, search, number of runs) is run again. Nothing is
shared but files, so the jobs can be split over machines (`--shard i/n`) writing to the same
folder, or to folders merged afterwards.
"""

import glob
import hashlib
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

from pidsmaker.benchmark.spec import (
    SpecError,
    config_args,
    config_name,
    fmt_value,
    load_spec,
    rank_key,
    stage_candidates,
)

REPRODUCIBLE_ENV = {"PYTHONHASHSEED": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
KEEP_DIRS = ("trained_models", "stored_models")
KEEP_EVAL_MAX_BYTES = 200 * 1024**2


def _write_json(path, data):
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def code_version():
    """PIDSMaker version, and the commit of the checkout when it is a git one (`<sha>-dirty` with
    uncommitted changes)."""
    import pidsmaker

    version = getattr(pidsmaker, "__version__", None)
    if version is None:
        try:
            from importlib.metadata import version as pkg_version

            version = pkg_version("pidsmaker")
        except Exception:
            version = "unknown"
    root = os.path.dirname(os.path.dirname(os.path.abspath(pidsmaker.__file__)))
    try:
        sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        if sha and subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                                  capture_output=True, text=True, timeout=10).stdout.strip():
            sha += "-dirty"  # uncommitted changes: the commit alone does not reproduce the runs
    except (OSError, subprocess.SubprocessError):
        sha = ""
    return version, sha or version


# --------------------------------------------------------------------------------------------
# Jobs


def plan_jobs(spec, tuned=False, run_n_times=None, systems=None, datasets=None, metric=None):
    """One job per system and dataset of the spec, in its order. With `tuned`, every job runs the
    tuned config of the system (`--tuned`) instead of a search."""
    n = run_n_times or spec["run_n_times"]
    version, code = code_version()
    jobs = []
    unknown = set(systems or []) - set(spec["systems"])
    if unknown:
        raise SpecError(f"--systems: {sorted(unknown)} not in the spec ({', '.join(spec['systems'])})")
    for sid, s in spec["systems"].items():
        if systems and sid not in systems:
            continue
        if s.get("unset"):
            raise SpecError(f"systems.{sid}: set the environment variable(s) {', '.join(s['unset'])} "
                            f"used in its args, or leave it out with --systems")
        for ds in s["datasets"]:
            if datasets and ds not in datasets:
                continue
            args = s["args"] + s["dataset_args"].get(ds, [])
            search = {} if tuned else s["search"]
            if tuned:
                args = args + ["--tuned"]
            job = {
                "id": f"{sid}__{ds}", "board": sid, "system": s["model"], "dataset": ds,
                "name": s["name"], "family": s["family"], "extra": args,
                "search": {k: [kind, vals] for k, (kind, vals) in search.items()},
                "follow": spec["follow"], "metric": metric or spec["metric"], "tiebreak": spec["tiebreak"],
                "n_runs": n, "mode": "tuned" if tuned else ("search" if search else "single"),
                "spec": spec["name"],
                "tuned": bool(search), "code": code, "version": version,
                "timeout_h": spec.get("timeout_h"),
            }
            job["plan"] = plan_hash(job)
            jobs.append(job)
    return jobs


def plan_hash(job):
    keys = ("system", "dataset", "extra", "search", "follow", "metric", "tiebreak", "n_runs", "mode")
    return hashlib.sha1(json.dumps({k: job[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:12]


def run_n_times_args(n):
    """Arguments of the pipeline for n runs of a config: the features are computed once, and run i
    trains with the training seed + i (the `run_n_times` experiment restarting from the training)."""
    if n <= 1:
        return []
    return ["--experiment=run_n_times", f"--experiment.uncertainty.deep_ensemble.iterations={n}",
            "--experiment.uncertainty.deep_ensemble.restart_from=training"]


def select_metric(job):
    """Metric and tie-break the configs of a job are ranked by: their mean over the runs when
    each config runs several times."""
    suffix = "_mean" if job["n_runs"] > 1 else ""
    return job["metric"] + suffix, job["tiebreak"] + suffix


def shard(jobs, spec_str, costs=None):
    """The jobs of shard `i/n` (1-based), in the order of `jobs`: every n-th job from the i-th, or,
    with `costs` ({job id: estimated hours}), the jobs spread so that the shards get about the same
    hours (the longest first to the least loaded shard; a job without a cost counts as the median)."""
    i, n = (int(x) for x in spec_str.split("/"))
    if not 1 <= i <= n:
        raise ValueError(f"--shard {spec_str}: expected i/n with 1 <= i <= n")
    if not costs:
        return jobs[i - 1 :: n]
    known = sorted(costs[j["id"]] for j in jobs if j["id"] in costs)
    default = known[len(known) // 2] if known else 1.0
    cost = {j["id"]: costs.get(j["id"], default) for j in jobs}
    load, owner = [0.0] * n, {}
    for k, j in sorted(enumerate(jobs), key=lambda kj: (-cost[kj[1]["id"]], kj[0])):
        s = min(range(n), key=lambda s: (load[s], s))
        owner[k] = s
        load[s] += cost[j["id"]]
    return [j for k, j in enumerate(jobs) if owner[k] == i - 1]


# --------------------------------------------------------------------------------------------
# Config defaults, resolved with PIDSMaker's config code

_RESOLVE_LOCK = threading.Lock()
_RESOLVED = {}


def resolve_values(model, dataset, args, keys):
    """Values of the dotted config `keys` for `<model> <dataset> <args>` (e.g. the default
    lr of a system)."""
    cache_key = (model, dataset, tuple(args), tuple(keys))
    with _RESOLVE_LOCK:
        if cache_key in _RESOLVED:
            return _RESOLVED[cache_key]
        import contextlib
        import io
        import tempfile
        import warnings

        from pidsmaker.config import get_runtime_required_args, get_yml_cfg

        argv = [model, dataset, *args, f"--artifact_dir={tempfile.gettempdir()}/pm_benchmark_resolve/"]
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            cfg = get_yml_cfg(get_runtime_required_args(args=argv))
        out = {}
        for k in keys:
            node = cfg
            for part in k.split("."):
                node = getattr(node, part) if not isinstance(node, dict) else node[part]
            out[k] = node
        _RESOLVED[cache_key] = out
        return out


# --------------------------------------------------------------------------------------------
# Running


class Runner:
    def __init__(self, out, jobs, parallel=1, gpus=None, threads=None, timeout_h=None,
                 keep_artifacts="models", wandb_project=None, wandb_online=False, python=None, log=print,
                 bundle_scores=True):
        self.out = os.path.abspath(out)
        self.jobs = jobs
        self.parallel = max(1, parallel)
        self.gpus = gpus
        self.threads = threads or max(1, (os.cpu_count() or 1) // self.parallel)
        self.timeout_h = timeout_h
        self.keep_artifacts = keep_artifacts
        self.bundle_scores = bundle_scores
        # W&B: `<entity>/<project>` (or `<project>`, in the default entity); each config is a run,
        # logged offline in its folder unless `wandb_online` (see sync_wandb)
        self.wandb_project = wandb_project
        self.wandb_online = wandb_online
        self.python = python or sys.executable
        self.log = log
        self.host = socket.gethostname()
        self._procs = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # `parallel` slots shared by all the configs (one GPU process each): a job takes a slot per
        # config it runs, so the configs of one stage of a search run at the same time when free
        self._free_slots = queue.Queue()
        for s in range(self.parallel):
            self._free_slots.put(s)

    def _acquire_slot(self):
        while True:
            if self._stop.is_set():
                raise KeyboardInterrupt
            try:
                return self._free_slots.get(timeout=1)
            except queue.Empty:
                pass

    # ---- one config

    def command(self, job, art_dir, result_file, args):
        cmd = [self.python, "-m", "pidsmaker.cli", job["system"], job["dataset"],
               f"--artifact_dir={art_dir}/", "--keep_best_epoch_only", "--save_weights",
               f"--metrics_file={result_file}", *args]
        return cmd + run_n_times_args(job["n_runs"])

    def run_config(self, job, name, args, values, effective):
        run_dir = os.path.join(self.out, "runs", job["id"])
        cfg_dir = os.path.join(run_dir, name)
        info_file, res_file = os.path.join(cfg_dir, "info.json"), os.path.join(cfg_dir, "result.json")
        info = _read_json(info_file)
        if info is not None and info.get("args") == args:  # done in an earlier run
            info["result"] = _read_json(res_file)
            return info
        slot = self._acquire_slot()
        try:
            return self._run_config(job, slot, name, args, values, effective, run_dir, cfg_dir,
                                    info_file, res_file)
        finally:
            self._free_slots.put(slot)

    def _run_config(self, job, slot, name, args, values, effective, run_dir, cfg_dir, info_file, res_file):
        os.makedirs(cfg_dir, exist_ok=True)
        if os.path.exists(res_file):
            os.remove(res_file)
        cmd = self.command(job, os.path.join(run_dir, "artifacts"), res_file, args)
        env = {**os.environ, **REPRODUCIBLE_ENV, "PYTHONUNBUFFERED": "1",
               "OMP_NUM_THREADS": str(self.threads), "MKL_NUM_THREADS": str(self.threads)}
        wandb_info = None
        if self.wandb_project:
            entity, _, project = self.wandb_project.rpartition("/")
            run_id = hashlib.sha1(f"{job['id']}/{name}/{time.time()}/{os.getpid()}".encode()).hexdigest()[:16]
            tags = [job["board"], job["dataset"], job.get("spec", ""), job["mode"]]
            cmd += ["--wandb", f"--project={project}", f"--exp={job['id']}/{name}",
                    f"--tags={','.join(t for t in tags if t)}"]
            env.update(WANDB_RUN_ID=run_id, WANDB_RUN_GROUP=job["id"], WANDB_DIR=cfg_dir,
                       WANDB_MODE="online" if self.wandb_online else "offline")
            if entity:
                env["WANDB_ENTITY"] = entity
            wandb_info = {"entity": entity or None, "project": project, "id": run_id,
                          "mode": env["WANDB_MODE"]}
        else:
            env["WANDB_MODE"] = "disabled"
        if self.gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpus[slot % len(self.gpus)])
        with open(os.path.join(cfg_dir, "cmd.txt"), "w") as f:
            f.write(" ".join(cmd) + "\n")
        self._mark_running(job, name)
        timeout = job.get("timeout_h") or self.timeout_h
        start = time.time()
        with open(os.path.join(cfg_dir, "run.log"), "w") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            with self._lock:
                self._procs.add(proc)
            try:
                rc = proc.wait(timeout=timeout * 3600 if timeout else None)
                timed_out = False
            except subprocess.TimeoutExpired:
                self._kill(proc)
                rc, timed_out = proc.wait(), True
            finally:
                with self._lock:
                    self._procs.discard(proc)
        if self._stop.is_set():
            raise KeyboardInterrupt
        info = {"name": name, "args": args, "values": values, **effective, "returncode": rc,
                "timed_out": timed_out, "wall_s": round(time.time() - start, 1), "host": self.host,
                "end": time.time(), "wandb": wandb_info}
        _write_json(info_file, info)
        info["result"] = _read_json(res_file)
        status = "ok" if info["result"] else ("timed out" if timed_out else f"failed ({rc})")
        metric, _ = select_metric(job)
        score = (info["result"] or {}).get(metric)
        self.log(f"  {job['id']} {name}: {status}"
                 + (f", {metric} {score:.3f}" if isinstance(score, (int, float)) else "")
                 + f" ({info['wall_s'] / 60:.1f} min)")
        return info

    # ---- one job

    def _mark_running(self, job, config):
        _write_json(os.path.join(self.out, "runs", job["id"], "RUNNING"),
                    {"host": self.host, "pid": os.getpid(), "config": config, "since": time.time()})

    def run_job(self, job):
        run_dir = os.path.join(self.out, "runs", job["id"])
        os.makedirs(run_dir, exist_ok=True)
        self._mark_running(job, None)
        metric, tiebreak = select_metric(job)
        search = {k: (kind, vals) for k, (kind, vals) in job["search"].items()}
        follow = job["follow"]
        hp_keys = ["training.lr", "training.node_hid_dim", "training.node_out_dim"]
        keys = list(dict.fromkeys([*search, *follow, *follow.values(), *hp_keys]))
        defaults = resolve_values(job["system"], job["dataset"], job["extra"], keys)

        def effective(values):
            """lr and embedding sizes of a config, as resolved (shown on the leaderboard page)."""
            v = {**defaults, **values}
            for k, leader in follow.items():
                if leader in values and k not in values and defaults.get(k) == defaults.get(leader):
                    v[k] = values[leader]
            return {"lr": v["training.lr"], "node_hid_dim": v["training.node_hid_dim"],
                    "node_out_dim": v["training.node_out_dim"]}

        start = time.time()
        infos = {}
        default_values = {k: fmt_value(defaults[k], defaults[k]) for k in search}
        default_name = config_name(default_values, list(search)) if search else (
            "tuned" if job["mode"] == "tuned" else "default")

        def run(values):
            name = config_name(values, list(search)) if search else default_name
            if name not in infos:
                infos[name] = None  # keeps the order of the configs
                args = job["extra"] + config_args(values, defaults, follow)
                infos[name] = self.run_config(job, name, args, values, effective(values))
            return infos[name]

        def run_stage(candidates):
            """The configs of one stage, at the same time (each takes a free slot). The first
            config of a job runs alone: it builds the artifacts the others reuse (graphs, features)."""
            candidates = list(candidates)
            if not any(infos.values()):
                run(candidates.pop(0))
            if len(candidates) <= 1:
                return [run(v) for v in candidates]
            with ThreadPoolExecutor(len(candidates)) as ex:
                futures = [ex.submit(run, v) for v in candidates]
                return [f.result() for f in futures]

        def best_of(candidates):
            ok = [i for i in candidates if i and i.get("result")]
            return max(ok, key=lambda i: rank_key(i["result"], metric, tiebreak, i["name"] == default_name),
                       default=None)

        if not search:
            run({})
        else:
            best = dict(default_values)
            for stage in range(len(search)):
                run_stage(stage_candidates(search, defaults, best, stage))
                b = best_of(infos.values())
                if b is not None:
                    best = dict(b["values"])
        best = best_of(infos.values())
        summary = {
            "job_id": job["id"], "system": job["system"], "board": job["board"], "dataset": job["dataset"],
            "host": self.host, "machine": self.host, "metric": metric, "tiebreak": tiebreak,
            "n_runs": job["n_runs"], "plan": job["plan"], "default": default_name,
            "best": best and best["name"], "configs": list(infos.values()),
            "wall_s": round(sum(i["wall_s"] for i in infos.values()), 1), "end": time.time(),
        }
        if best is not None:
            try:
                summary["bundle"] = os.path.relpath(
                    bundle_best(self.out, job, best, summary, scores=self.bundle_scores), self.out)
            except Exception as e:  # noqa: BLE001  (the results are kept without the bundle)
                self.log(f"  {job['id']}: could not bundle the best config: {e!r}")
        art_dir = os.path.join(run_dir, "artifacts")
        if self.keep_artifacts == "none":
            shutil.rmtree(art_dir, ignore_errors=True)
        elif self.keep_artifacts == "models":
            summary["artifacts_kept_gb"] = prune_artifacts(art_dir)
        _write_json(os.path.join(run_dir, "summary.json"), summary)
        os.makedirs(os.path.join(self.out, "collected"), exist_ok=True)
        _write_json(os.path.join(self.out, "collected", f"{job['id']}.json"), summary)
        try:
            os.remove(os.path.join(run_dir, "RUNNING"))
        except OSError:
            pass
        b = (best or {}).get("result") or {}
        score = b.get(metric)
        self.log(f"done {job['id']} in {(time.time() - start) / 60:.1f} min: best "
                 + (f"{best['name']}, {metric} {score:.3f}" if isinstance(score, (int, float))
                    else "none (every config failed)"))
        return summary

    # ---- all jobs

    def pending(self):
        """The jobs to run: not finished with the same plan."""
        todo = []
        for job in self.jobs:
            s = _read_json(os.path.join(self.out, "runs", job["id"], "summary.json"))
            if s is None or s.get("plan") != job["plan"]:
                todo.append(job)
        return todo

    def _kill(self, proc):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired, PermissionError):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def run(self):
        todo = self.pending()
        done = len(self.jobs) - len(todo)
        self.log(f"{len(self.jobs)} jobs: {done} done, {len(todo)} to run, {self.parallel} at a time"
                 + (f" on GPUs {','.join(map(str, self.gpus))}" if self.gpus else "") + f" -> {self.out}")
        for job in todo:  # a changed plan: its old summary is stale
            stale = os.path.join(self.out, "runs", job["id"], "summary.json")
            if os.path.exists(stale):
                os.remove(stale)
        failures = []

        def worker(job):
            if self._stop.is_set():
                return
            try:
                self.log(f"start {job['id']}")
                self.run_job(job)
            except KeyboardInterrupt:
                pass
            except Exception as e:  # noqa: BLE001  (one job failing does not stop the others)
                failures.append((job["id"], repr(e)))
                self.log(f"error {job['id']}: {e!r}")

        pool = ThreadPoolExecutor(self.parallel)
        futures = [pool.submit(worker, j) for j in todo]
        try:
            for f in futures:
                while not f.done():
                    time.sleep(0.5)
        except KeyboardInterrupt:
            self.log("Stopping: the running configs are killed; run the same command to resume.")
            self._stop.set()
            for f in futures:
                f.cancel()
            with self._lock:
                procs = list(self._procs)
            for p in procs:
                self._kill(p)
            pool.shutdown(wait=True)
            for job in todo:
                marker = os.path.join(self.out, "runs", job["id"], "RUNNING")
                m = _read_json(marker)
                if m and m.get("host") == self.host and m.get("pid") == os.getpid():
                    os.remove(marker)
            raise
        pool.shutdown(wait=True)
        return failures


def prune_artifacts(art_dir):
    """Deletes the artifacts that can be recomputed and take the space (graphs, features, edge
    losses), keeps the models and the evaluation outputs (but its files over 200 MB). Returns
    the GB kept."""
    kept = 0
    if not os.path.isdir(art_dir):
        return 0.0
    for dirpath, dirnames, filenames in os.walk(art_dir, topdown=False):
        parts = os.path.relpath(dirpath, art_dir).split(os.sep)
        for f in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
            path = os.path.join(dirpath, f)
            if os.path.islink(path):
                # A link to the outputs of an earlier task (e.g. the graphs of the construction in
                # the transformation), possibly pruned already: no space of its own
                if not any(d in parts for d in KEEP_DIRS):
                    os.remove(path)
                continue
            size = os.path.getsize(path)
            if any(d in parts for d in KEEP_DIRS) or (parts[0] == "evaluation" and size <= KEEP_EVAL_MAX_BYTES):
                kept += size
            else:
                os.remove(path)
        if dirpath != art_dir and not os.listdir(dirpath):
            os.rmdir(dirpath)
    return round(kept / 1024**3, 3)


# --------------------------------------------------------------------------------------------
# Bundle of the best config: what is published (see upload.py)


def environment():
    """Versions of PIDSMaker and its main dependencies, and the GPU."""
    from importlib.metadata import PackageNotFoundError, version

    def v(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    pm_version, commit = code_version()
    env = {"pidsmaker": pm_version, "commit": commit, "python": sys.version.split()[0],
           "torch": v("torch"), "torch_geometric": v("torch_geometric"), "cuda": None, "gpu": None}
    try:
        import torch

        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return env


def bundle_dir(out, job):
    return os.path.join(out, "best", job["dataset"], job["board"])


def _copy_models(src_dir, dst_dir, epoch=None):
    """Copies the weights of trained_models/ (those of `model_epoch_<epoch>/`, the selected
    epoch, when given; triage may keep another one), flat, as `--from_weights` reads them
    (state_dict.pkl), and the other files of the folder (e.g. the models of a featurization)."""
    copied = []
    if not src_dir or not os.path.isdir(src_dir):
        return copied
    for root, _, files in os.walk(src_dir):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), src_dir)
            parts = rel.split(os.sep)
            if parts[0].startswith("model_epoch_") and epoch is not None and parts[0] != f"model_epoch_{epoch}":
                continue
            dst_rel = os.path.join(*parts[1:]) if parts[0].startswith("model_epoch_") and len(parts) > 1 else rel
            dst = os.path.join(dst_dir, dst_rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(root, f), dst)
            copied.append(os.path.relpath(dst, dst_dir))
    return copied


def _export_scores(eval_dir, epoch, dst_dir):
    """The scores of an epoch as Parquet: edge_scores.parquet (one row per test edge: srcnode,
    dstnode, time, edge_type, its score `loss`, and its labels) and, for node-level evaluations,
    node_scores.parquet (node, score, y_true, y_pred, attack: -1 for benign nodes)."""
    import numpy as np
    import pandas as pd
    import torch

    written = []
    if not eval_dir or epoch is None:
        return written
    os.makedirs(dst_dir, exist_ok=True)
    edge_file = os.path.join(eval_dir, f"edge_scores_model_epoch_{epoch}.pkl")
    if os.path.exists(edge_file):
        df = torch.load(edge_file, weights_only=False)
        df = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        df.to_parquet(os.path.join(dst_dir, "edge_scores.parquet"), index=False, compression="zstd")
        written.append("edge_scores.parquet")
    node_file = os.path.join(eval_dir, f"scores_model_epoch_{epoch}.pkl")
    if os.path.exists(node_file):
        d = torch.load(node_file, weights_only=False)
        if "nodes" in d:
            node2attacks = d.get("node2attacks") or {}
            nodes = np.asarray(d["nodes"], dtype=np.int64)
            attack = np.array([min(node2attacks[n]) if n in node2attacks else -1 for n in nodes.tolist()],
                              dtype=np.int16)
            pd.DataFrame({"node": nodes, "score": np.asarray(d["pred_scores"], dtype=np.float32),
                          "y_true": np.asarray(d["y_truth"], dtype=np.int8),
                          "y_pred": np.asarray(d["y_preds"], dtype=np.int8), "attack": attack}).to_parquet(
                os.path.join(dst_dir, "node_scores.parquet"), index=False, compression="zstd")
            written.append("node_scores.parquet")
    return written


def bundle_best(out, job, best, summary, scores=True):
    """Gathers what reproduces the best config of a job into <out>/best/<dataset>/<system>/: its
    weights (one folder per run with several runs), resolved config, command, metrics, score
    distribution, and a README with the commit and versions. Returns the folder."""
    dst = bundle_dir(out, job)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    result = best.get("result") or {}
    paths = result.get("paths") or []
    runs = result.get("runs") or [result]
    weights, score_files = [], []
    for i, p in enumerate(paths):
        epoch = (runs[i] if i < len(runs) else {}).get("epoch")
        wdir = os.path.join(dst, "weights") if len(paths) == 1 else os.path.join(dst, "weights", f"run_{i + 1}")
        weights += [os.path.relpath(os.path.join(wdir, f), dst)
                    for f in _copy_models(p.get("trained_models"), wdir, epoch)]
        fdir = os.path.join(wdir, "featurization")  # where --from_weights reads them
        weights += [os.path.relpath(os.path.join(fdir, f), dst)
                    for f in _copy_models(p.get("featurization_models"), fdir)]
        if i == 0 and p.get("config") and os.path.exists(p["config"]):
            shutil.copy2(p["config"], os.path.join(dst, "config.yml"))
        if scores:
            sdir = os.path.join(dst, "scores") if len(paths) == 1 else os.path.join(dst, "scores", f"run_{i + 1}")
            score_files += [os.path.relpath(os.path.join(sdir, f), dst)
                            for f in _export_scores(p.get("evaluation"), epoch, sdir)]
        svg = os.path.join(p.get("evaluation") or "", f"distribution_model_epoch_{epoch}.svg")
        if os.path.exists(svg):
            name = "distribution.svg" if i == 0 else f"distribution_run_{i + 1}.svg"
            shutil.copy2(svg, os.path.join(dst, name))
    metric, _ = select_metric(job)
    cli_args = [a for a in best["args"]]
    cli_args += run_n_times_args(job["n_runs"])
    command = " ".join(["pidsmaker", job["system"], job["dataset"], *cli_args])
    meta = {
        "system": job["board"], "model": job["system"], "dataset": job["dataset"],
        "config": best["name"], "default_config": summary["default"], "metric": metric,
        "score": result.get(metric), "score_std": result.get(f"{job['metric']}_std") if job["n_runs"] > 1 else None,
        "n_runs": job["n_runs"], "seeds": [p.get("seeds") for p in paths], "epochs": [r.get("epoch") for r in runs],
        "command": command, "args": cli_args, "search": job["search"], "mode": job["mode"],
        "environment": environment(), "date": time.strftime("%Y-%m-%d"), "weights": sorted(weights),
        "scores": sorted(score_files),
    }
    meta["weights"] = share_featurization(dst, meta["weights"])
    _write_json(os.path.join(dst, "meta.json"), meta)
    with open(os.path.join(dst, "metrics.json"), "w") as f:
        json.dump({k: v for k, v in result.items() if k != "paths"}, f, indent=1)
    with open(os.path.join(dst, "command.txt"), "w") as f:
        f.write(command + "\n")
    with open(os.path.join(dst, "README.md"), "w") as f:
        f.write(model_card(meta))
    return dst


def _tree_digest(path):
    """(relative path, size, sha1) of the files of a folder."""
    import hashlib

    out = []
    for root, _, files in os.walk(path):
        for f in sorted(files):
            full = os.path.join(root, f)
            h = hashlib.sha1()
            with open(full, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(chunk)
            out.append((os.path.relpath(full, path), os.path.getsize(full), h.hexdigest()))
    return sorted(out)


def share_featurization(dst, weights):
    """When the runs of a bundle share their featurization (the runs restart from the training),
    keeps one copy of its models, in weights/featurization/, instead of one per run. Returns the
    list of weight files updated."""
    runs = sorted(glob.glob(os.path.join(dst, "weights", "run_*", "featurization")))
    if len(runs) < 2 or len({json.dumps(_tree_digest(r)) for r in runs}) != 1:
        return weights
    shared = os.path.join(dst, "weights", "featurization")
    shutil.rmtree(shared, ignore_errors=True)
    shutil.move(runs[0], shared)
    for r in runs[1:]:
        shutil.rmtree(r)
    out = []
    for w in weights:
        parts = w.split("/")
        if len(parts) > 3 and parts[0] == "weights" and parts[1].startswith("run_") and parts[2] == "featurization":
            w = "/".join(["weights", "featurization", *parts[3:]])
        if w not in out:
            out.append(w)
    return sorted(out)


def share_featurization_of_bundle(dst):
    """`share_featurization` on a bundle written before it existed: updates its meta.json and
    README. Returns whether it changed."""
    meta = _read_json(os.path.join(dst, "meta.json"))
    if not meta:
        return False
    weights = share_featurization(dst, meta.get("weights") or [])
    if weights == meta.get("weights"):
        return False
    meta["weights"] = weights
    _write_json(os.path.join(dst, "meta.json"), meta)
    with open(os.path.join(dst, "README.md"), "w") as f:
        f.write(model_card(meta))
    return True


def model_card(meta):
    """README of a bundle: what was run, how to reproduce it, and how to reuse the weights."""
    env = meta["environment"]
    score = meta["score"]
    score_txt = "n/a" if not isinstance(score, (int, float)) else f"{score:.3f}"
    if isinstance(meta.get("score_std"), (int, float)):
        score_txt += f" ± {meta['score_std']:.3f} over {meta['n_runs']} runs"
    lines = [
        f"# {meta['system']} on {meta['dataset']}",
        "",
        f"Best config (`{meta['config']}`) of a [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) "
        f"benchmark: **{meta['metric']} {score_txt}**.",
        "",
        "| | |", "|---|---|",
        f"| System | `{meta['model']}` |",
        f"| Dataset | `{meta['dataset']}` |",
        f"| PIDSMaker | {env.get('pidsmaker')} (commit `{env.get('commit')}`) |",
        f"| PyTorch / PyG / CUDA | {env.get('torch')} / {env.get('torch_geometric')} / {env.get('cuda')} |",
        f"| GPU | {env.get('gpu')} |",
        f"| Seeds | {', '.join(json.dumps(s) for s in meta['seeds']) or 'default'} |",
        f"| Best epoch(s) | {', '.join(str(e) for e in meta['epochs'])} |",
        f"| Date | {meta['date']} |",
        "",
        "## Reproduce",
        "",
        "Train and evaluate from scratch, at the commit above:",
        "",
        "```shell",
        meta["command"],
        "```",
        "",
        "## Files",
        "",
        "- `config.yml`: the resolved config of the run;",
        "- `command.txt`: the command above; `metrics.json`: all the metrics of the best epoch"
        + (" (mean, std, min and max over the runs, and each run)" if meta["n_runs"] > 1 else "") + ";",
        "- `distribution.svg`: the distribution of the anomaly scores, benign vs attack;",
        "- `scores/`: the scores of the best epoch on the test set"
        + (", one folder per run" if meta["n_runs"] > 1 else "") + ": `edge_scores.parquet` (one row per "
        "test edge: `srcnode`, `dstnode`, `time`, `edge_type`, its score `loss` and labels) and, for "
        "node-level systems, `node_scores.parquet` (`node`, `score`, `y_true`, `y_pred`, `attack`, -1 "
        "if benign). Node ids are the `index_id` of the nodes in the dataset;",
        "- `weights/`: the weights of the best epoch (`state_dict.pkl`, or `submodels.pkl` for ThreaTrace) "
        "and the models of the featurization (`featurization/`)"
        + ("; one folder per run (`run_1/`, ...), and one `featurization/` when the runs share it"
           if meta["n_runs"] > 1 else "") + ".",
        "",
    ]
    target = f"weights/{meta['model']}/{meta['dataset']}/"
    if meta["n_runs"] > 1:
        lines += [
            f"To evaluate run *i* with its weights instead of training, copy `weights/run_<i>/` (and "
            f"`weights/featurization/` if there) to `{target}` in PIDSMaker, and add `--from_weights` to "
            "the command without its `--experiment` arguments, with the training seed of the run "
            "(`--training.seed=<seed>`, see *Seeds* above), e.g. for the first run:",
            "",
            "```shell",
            "# BUNDLE: this folder; PIDSMAKER: your clone of PIDSMaker",
            f"mkdir -p $PIDSMAKER/{target} && cp -r $BUNDLE/weights/run_1/. $PIDSMAKER/{target}",
            f"[ -d $BUNDLE/weights/featurization ] && cp -r $BUNDLE/weights/featurization $PIDSMAKER/{target}",
            "```",
            "",
        ]
    else:
        lines += [
            f"To evaluate with these weights instead of training, copy the content of `weights/` to "
            f"`{target}` in your clone of PIDSMaker and add `--from_weights` to the command.",
            "",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Output folder


def write_out(out, spec, jobs):
    """Writes the spec and the jobs into the output folder. Several shards write the same jobs."""
    os.makedirs(out, exist_ok=True)
    spec_file = os.path.join(out, "spec.yml")
    text = open(spec["path"]).read()
    if not os.path.exists(spec_file) or open(spec_file).read() != text:
        with open(spec_file, "w") as f:
            f.write(text)
    old = _read_json(os.path.join(out, "jobs.json")) or []
    ids = {j["id"] for j in jobs}
    # Jobs of other runs into the same folder (e.g. other systems) are kept
    merged = jobs + [j for j in old if j["id"] not in ids]
    _write_json(os.path.join(out, "jobs.json"), merged)


def job_states(out, jobs=None):
    """{job id: {status, ...}} from the files of the output folder: done (summary.json), running
    (RUNNING, by a live process of this host or another host), interrupted (RUNNING left by a dead
    process of this host), or pending."""
    jobs = jobs if jobs is not None else (_read_json(os.path.join(out, "jobs.json")) or [])
    host = socket.gethostname()
    states = {}
    for job in jobs:
        run_dir = os.path.join(out, "runs", job["id"])
        s = _read_json(os.path.join(run_dir, "summary.json")) or _read_json(
            os.path.join(out, "collected", f"{job['id']}.json"))
        if s is not None and s.get("plan", job.get("plan")) == job.get("plan"):
            states[job["id"]] = {"status": "done", "machine": s.get("machine"), "end": s.get("end"),
                                 "summary": s}
            continue
        m = _read_json(os.path.join(run_dir, "RUNNING"))
        if m:
            alive = True
            if m.get("host") == host:
                try:
                    os.kill(m["pid"], 0)
                except (OSError, KeyError):
                    alive = False
            states[job["id"]] = {"status": "running" if alive else "interrupted", "machine": m.get("host"),
                                 "config": m.get("config"), "since": m.get("since")}
            continue
        configs = [d for d in os.listdir(run_dir) if os.path.exists(os.path.join(run_dir, d, "info.json"))] \
            if os.path.isdir(run_dir) else []
        states[job["id"]] = {"status": "interrupted" if configs else "pending", "configs_done": len(configs)}
    return states


def load_spec_and_jobs(spec_name, tuned=False, run_n_times=None, systems=None, datasets=None, metric=None):
    spec = load_spec(spec_name)
    jobs = plan_jobs(spec, tuned=tuned, run_n_times=run_n_times, systems=systems, datasets=datasets,
                     metric=metric)
    return spec, jobs


def dump_plan(jobs, out):
    """Text of the plan (`--dry-run`)."""
    lines = []
    for j in jobs:
        search = ", ".join(f"{k} {'x' if kind == 'factors' else '='}{vals}" for k, (kind, vals) in j["search"].items())
        lines.append(f"{j['id']}: pidsmaker {j['system']} {j['dataset']} {' '.join(j['extra'])}".rstrip()
                     + (f"  [search {search}]" if search else f"  [{j['mode']}]")
                     + (f"  x{j['n_runs']} runs" if j["n_runs"] > 1 else ""))
    return "\n".join(lines) + f"\n{len(jobs)} jobs -> {os.path.abspath(out)}"


def yaml_dump(d):
    return yaml.safe_dump(d, sort_keys=False)


def merge(dst, sources, artifacts=False, log=print):
    """Merges the benchmark folders of several machines (e.g. one per `--shard`) into `dst`: the
    jobs, and for every job its configs (cmd.txt, run.log, metrics), summary and bundle. The
    artifacts of the jobs are left out unless `artifacts`. A job finished in several sources is
    taken from the one where it ended last."""
    os.makedirs(dst, exist_ok=True)
    jobs = {j["id"]: j for j in (_read_json(os.path.join(dst, "jobs.json")) or [])}
    ends = {}
    for jid in jobs:
        s = _read_json(os.path.join(dst, "runs", jid, "summary.json"))
        if s:
            ends[jid] = s.get("end") or 0
    copied = 0
    for src in sources:
        src_jobs = _read_json(os.path.join(src, "jobs.json"))
        if src_jobs is None:
            raise FileNotFoundError(f"{src}: not a benchmark folder (no jobs.json)")
        for j in src_jobs:
            jobs.setdefault(j["id"], j)
        if not os.path.exists(os.path.join(dst, "spec.yml")) and os.path.exists(os.path.join(src, "spec.yml")):
            shutil.copy2(os.path.join(src, "spec.yml"), os.path.join(dst, "spec.yml"))
        for j in src_jobs:
            run_dir = os.path.join(src, "runs", j["id"])
            s = _read_json(os.path.join(run_dir, "summary.json"))
            if s is None or (s.get("end") or 0) <= ends.get(j["id"], -1):
                continue
            # The job as this machine ran it: its plan may differ from the other machines' when
            # its args expand environment variables (e.g. a path of weights on that machine)
            jobs[j["id"]] = j
            ignore = None if artifacts else shutil.ignore_patterns("artifacts", "RUNNING")
            shutil.rmtree(os.path.join(dst, "runs", j["id"]), ignore_errors=True)
            # Links are copied as links: those of the W&B runs point to files that may be gone
            shutil.copytree(run_dir, os.path.join(dst, "runs", j["id"]), ignore=ignore, symlinks=True)
            os.makedirs(os.path.join(dst, "collected"), exist_ok=True)
            _write_json(os.path.join(dst, "collected", f"{j['id']}.json"), s)
            bundle = os.path.join(src, "best", j["dataset"], j.get("board", j["system"]))
            if os.path.isdir(bundle):
                target = os.path.join(dst, "best", j["dataset"], j.get("board", j["system"]))
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(bundle, target, symlinks=True)
                share_featurization_of_bundle(target)
            ends[j["id"]] = s.get("end") or 0
            copied += 1
    _write_json(os.path.join(dst, "jobs.json"), list(jobs.values()))
    log(f"Merged {copied} finished jobs from {len(sources)} folders into {dst} ({len(jobs)} jobs)")
    return copied


# --------------------------------------------------------------------------------------------
# Weights & Biases


def _local_wandb_summary(cfg_dir, run_id):
    """The summary of the offline W&B run `run_id` of a config folder, or {}."""
    files = glob.glob(os.path.join(cfg_dir, "wandb", f"offline-run-*-{run_id}", "files", "wandb-summary.json"))
    summary = _read_json(files[0]) if files else None
    return {k: v for k, v in (summary or {}).items() if not k.startswith("_")}


def _sync_offline_run(run_dir, project, entity=None, keep_paths=False):
    """Uploads a W&B run logged offline (`wandb sync`): by default, a copy of it without the paths
    and names of the machine that ran it (wandb_clean). Returns None, or the error."""
    import tempfile

    from pidsmaker.benchmark.wandb_clean import clean_offline_run

    with tempfile.TemporaryDirectory(prefix="pidsmaker_wandb_") as tmp:
        try:
            src = run_dir if keep_paths else clean_offline_run(run_dir, tmp)
        except (OSError, ValueError) as e:
            return f"could not copy the run: {e}"
        cmd = [sys.executable, "-m", "wandb", "sync", src, "--project", project]
        if entity:
            cmd += ["--entity", entity]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"wandb sync failed: {(r.stderr or r.stdout).strip()[-300:]}"
    if not keep_paths:  # `wandb sync` marked the copy as uploaded: mark the run
        for f in glob.glob(os.path.join(run_dir, "*.wandb")):
            open(f + ".synced", "w").close()
    return None


def sync_wandb(out, version="spec", log=print, keep_paths=False, project=None, again=False, workers=8):
    """Uploads the W&B runs of a benchmark logged offline (`wandb sync`), tags the best and default
    config of each job (`best`, `default`) and, with a version (by default, the `version` of the
    spec of the jobs), every run with `v<version>`, and writes <out>/wandb.json: the project and
    the URL of each run, used by the leaderboard. Only the run of the attempt that produced the
    result of each config is uploaded (not those of interrupted attempts).

    The runs are uploaded without the paths, hostnames and user names of the machines that ran
    them (see wandb_clean), unless `keep_paths`. `project` uploads them to another project than
    the one they were logged to, in the same entity. Can be run again: the runs already uploaded
    are marked (`run-<id>.wandb.synced`) and the tags already set are recorded in <config
    folder>/wandb_tags.json; `again` ignores both, to upload and tag the runs again (e.g. into
    another project). `workers` runs are uploaded in parallel."""

    jobs = _read_json(os.path.join(out, "jobs.json")) or []
    if version == "spec":
        from pidsmaker.benchmark.spec import spec_version

        version = spec_version(jobs)
    runs = []  # (job, its summary, info of the config, config folder, W&B of the run, offline run)
    for job in jobs:
        s = _read_json(os.path.join(out, "runs", job["id"], "summary.json"))
        for cfg_dir in sorted(glob.glob(os.path.join(out, "runs", job["id"], "*", "info.json"))):
            info = _read_json(cfg_dir) or {}
            w = info.get("wandb")
            if not w:
                continue
            cfg_dir = os.path.dirname(cfg_dir)
            w = dict(w, project=project or w["project"])
            run_dir = None
            if w.get("mode") == "offline":
                found = glob.glob(os.path.join(cfg_dir, "wandb", f"offline-run-*-{w['id']}"))
                if not found:
                    log(f"  {job['id']}/{info['name']}: no offline run of id {w['id']}")
                    continue
                run_dir = found[0]
            runs.append((job, s, info, cfg_dir, w, run_dir))

    def upload(run):
        job, _, info, _, w, run_dir = run
        if run_dir is None or (not again and glob.glob(os.path.join(run_dir, "*.wandb.synced"))):
            return run, False, None
        return run, True, _sync_offline_run(run_dir, w["project"], w.get("entity"), keep_paths)

    to_tag = []
    synced = tagged = 0
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for run, uploaded, error in ex.map(upload, runs):
            if error:
                log(f"  {run[0]['id']}/{run[2]['name']}: {error}")
                continue
            synced += uploaded
            if uploaded and synced % 50 == 0:
                log(f"  {synced} runs uploaded")
            to_tag.append(run)

    from pidsmaker.benchmark.wandb_clean import clean_summary

    record = {"runs": {}}
    api = None
    for job, s, info, cfg_dir, w, run_dir in to_tag:
        if api is None:
            import wandb

            api = wandb.Api(timeout=60)
        entity = w.get("entity") or api.default_entity
        path = f"{entity}/{w['project']}/{w['id']}"
        record.update(entity=entity, project=w["project"], url=f"https://wandb.ai/{entity}/{w['project']}")
        url = f"https://wandb.ai/{entity}/{w['project']}/runs/{w['id']}"
        record["runs"].setdefault(job["id"], {})[info["name"]] = url
        want = {t for t, c in (("best", (s or {}).get("best")), ("default", (s or {}).get("default")))
                if c == info["name"]}
        if version:
            want.add(f"v{version}")
        marker = os.path.join(cfg_dir, "wandb_tags.json")
        done = set() if again else set((_read_json(marker) or {}).get(w["id"], []))
        if want and not want <= done:
            try:
                run = api.run(path)
                # `run.update()` also writes the summary: right after a sync, the server may
                # not have it yet, so it is set from the run's local summary (not erased)
                local = _local_wandb_summary(cfg_dir, w["id"])
                if local and not keep_paths:
                    local = clean_summary(local, run_dir)
                empty = not dict(run.summary) and local
                if not want <= set(run.tags) or empty:
                    if empty:
                        run.summary.update(local)
                    run.tags = sorted(set(run.tags) | want)
                    run.update()
                    tagged += 1
                _write_json(marker, {w["id"]: sorted(want | done)})
            except Exception as e:  # noqa: BLE001
                log(f"  {job['id']}/{info['name']}: could not tag the run: {e!r}")
    _write_json(os.path.join(out, "wandb.json"), record)
    log(f"W&B: {synced} runs uploaded, {tagged} tagged, {sum(len(v) for v in record['runs'].values())} "
        f"runs in {record.get('url', 'no project')}")
    return record
