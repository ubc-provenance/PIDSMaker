"""Builds the leaderboard of the docs (docs/docs/guide/leaderboard.md) from the results of the
hyperparameter sweeps, and writes the tuned configs loaded by `--tuned`.

    python scripts/leaderboard/build_leaderboard.py

By default, the results are those copied into this repo, in scripts/leaderboard/results/ (by
`sync_results.py`, from the folder of the sweeps): the leaderboard is rebuilt from the repo alone.
`--results <folder of the sweeps>` reads them from the sweeps instead.

The results folder has the layout of the folder of the sweep harness (`harness/tune_job.py`):
- `jobs.json`: one job per system and dataset (`<system>__<dataset>`), with the default lr and
  widths of the system and its extra CLI args; `velox_spider__<dataset>` jobs run Velox with the
  pretrained SPIDER encoder once, at the hyperparameters of the SPIDER paper. Jobs whose id
  starts with `val_` are validation runs and are ignored.
- `collected/<job>.json`: the summary of each finished job (`harness/collect.py` copies them from
  all machines; it runs first unless `--no-collect`). `state.json`, if present, tells which jobs
  are still running or queued.
- `code_<sha>/`: the snapshot of PIDSMaker the jobs ran (its version and commit are reported).
- `envs/pids-up/`: the Python env of the runs (torch and PyG versions are reported).
- `env.json` (in the copy of the repo, instead of `code_<sha>/` and `envs/`): those versions.

Nothing is run: the config of each run is resolved with PIDSMaker's own config code
(`get_yml_cfg`), from the same args as the run's `cmd.txt`.

Writes:
- docs/docs/assets/leaderboard/leaderboard.json: everything the page shows but the configs;
- docs/docs/assets/leaderboard/configs.json: the resolved config of each best run (YAML text),
  loaded by the page when a system is opened;
- docs/docs/assets/leaderboard/leaderboard.csv: one row per system and dataset;
- config/tuned_baselines/<dataset>/tuned_<system>.yml for every finished sweep, and
  tuned_pretrained_velox.yml with the SPIDER hyperparameters of each dataset. Each file is
  checked: the config resolved with `--tuned` must equal the config of the best run.
"""

import argparse
import contextlib
import csv
import datetime as dt
import glob
import io
import json
import math
import os
import re
import subprocess
import sys
import warnings

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)  # this checkout of PIDSMaker, not an installed one
# The results of the sweeps, copied into the repo by sync_results.py
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Datasets of the leaderboard, in the order of the page: one ladder per dataset, and the mean
# over all of them. Override with --datasets.
DATASETS = ["CADETS_E3", "THEIA_E3", "CLEARSCOPE_E3", "CLEARSCOPE_E5", "THEIA_E5",
            "optc_h051", "optc_h201", "optc_h501", "ATLASV2_EDR"]

# Display name and family of each system (as on the Systems page)
SYSTEMS = {
    "velox": ("Velox", "prov"), "velox_spider": ("Velox + SPIDER", "prov"),
    "orthrus": ("Orthrus", "prov"), "ocrapt": ("OCR-APT", "prov"), "rcaid": ("R-Caid", "prov"),
    "flash": ("Flash", "prov"), "kairos": ("Kairos", "prov"), "magic": ("MAGIC", "prov"),
    "nodlink": ("NodLink", "prov"), "prographer": ("ProGrapher", "prov"),
    "threatrace": ("ThreaTrace", "prov"), "shadewatcher": ("ShadeWatcher", "prov"),
    "lares": ("LARES", "net"), "argus": ("Argus", "net"), "jbeil": ("Jbeil", "net"),
    "euler": ("Euler", "net"), "egraphsage": ("E-GraphSAGE", "net"), "anomal_e": ("Anomal-E", "net"),
}
# Systems known to produce no adp_score, noted on the page while they have no results yet. Once
# a system has results, the note comes from them instead: any system whose sweeps have an
# adp_score is ranked.
NO_ADP_SCORE = {"prographer": "evaluates time windows, which have no adp_score"}
SPIDER = "velox_spider"  # leaderboard id of the `velox_spider__<dataset>` jobs
WEIGHTS_ARG = "--featurization.pretrained.weights_path="
WEIGHTS_PLACEHOLDER = "<weights dir>"
# Searched hyperparameters (training.<name>) and the factors of harness/tune_job.py
HPARAMS = ["lr", "node_hid_dim", "node_out_dim"]
LR_FACTORS, WIDTH_FACTORS = (1.0, 0.1, 10.0), (0.5, 2.0)
METRICS = ["adp_score", "discrimination", "auc", "ap", "mcc", "precision", "recall", "tp", "fp",
           "fn", "percent_detected_attacks", "val_score", "epoch"]


# --------------------------------------------------------------------------------------------
# Results


def num(v):
    """Finite float, or None (NaN, inf, strings and missing values)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def fmt_lr(v):  # as in harness/tune_job.py
    return float(f"{v:.3g}")


def run_args(job, cfg_info):
    """CLI args of a config, as built by harness/tune_job.py (`cmd.txt`, without the harness'
    `--artifact_dir` and `--keep_best_epoch_only`)."""
    args = list(job.get("extra", []))
    args += [f"--training.lr={cfg_info['lr']}", f"--training.node_hid_dim={cfg_info['node_hid_dim']}"]
    if cfg_info.get("node_out_dim") is not None:
        args.append(f"--training.node_out_dim={cfg_info['node_out_dim']}")
    return args


def cmd_txt_args(results, job_id, cfg_name):
    """Args of `runs/<job>/<cfg>/cmd.txt`, when the run is on this machine."""
    path = os.path.join(results, "runs", job_id, cfg_name, "cmd.txt")
    if not os.path.exists(path):
        return None
    parts = open(path).read().split()
    i = parts.index(next(p for p in parts if p.endswith("tune_entry.py")))
    return [a for a in parts[i + 3:] if not a.startswith(("--artifact_dir=", "--keep_best_epoch_only"))]


def load_results(results):
    jobs = [j for j in json.load(open(os.path.join(results, "jobs.json")))
            if not j["id"].startswith("val_")]
    state = {}
    if os.path.exists(os.path.join(results, "state.json")):
        state = json.load(open(os.path.join(results, "state.json")))
    summaries = {}
    for p in glob.glob(os.path.join(results, "collected", "*.json")):
        s = json.load(open(p))
        if not s["job_id"].startswith("val_"):
            summaries[s["job_id"]] = s
    return jobs, state, summaries


def board_id(job):
    return SPIDER if job["id"].startswith(f"{SPIDER}__") else job["system"]


# --------------------------------------------------------------------------------------------
# Configs, resolved with PIDSMaker's config code


class Resolver:
    def __init__(self, artifact_dir):
        from pidsmaker.config import get_runtime_required_args, get_yml_cfg
        from pidsmaker.config.config import TASK_ARGS, Arg

        self._parse, self._get, self.task_args, self.Arg = (
            get_runtime_required_args, get_yml_cfg, TASK_ARGS, Arg)
        self.artifact_dir = artifact_dir

    def resolve(self, model, dataset, args):
        """Full config of a run, as a nested dict without the internal `_` keys."""
        argv = [model, dataset, *args, f"--artifact_dir={self.artifact_dir}"]
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            cfg = self._get(self._parse(args=argv))

        def to_dict(node):
            if isinstance(node, dict):
                return {k: to_dict(v) for k, v in node.items() if not str(k).startswith("_")}
            return node

        return to_dict(cfg)

    def effective(self, cfg):
        """The config without what has no effect on the run: the args of the methods that are not
        used (e.g. the encoders other than `training.encoder.used_methods`), the groups whose
        args are all unset (null), and `x` when `use_x` is false."""

        def chosen(value):
            if not isinstance(value, str):
                return set()
            return {m.strip() for m in value.split(",") if m.strip()}

        def all_null(v):
            return all(all_null(x) for x in v.values()) if isinstance(v, dict) else v is None

        def prune(node, spec):
            if not isinstance(node, dict):
                return node
            spec = spec if isinstance(spec, dict) else {}
            # Selectors: args whose value picks among sibling groups (used_method(s), decoder, ...)
            drop = set()
            for key, arg in spec.items():
                if isinstance(arg, self.Arg) and isinstance(arg.vals, list) and key in node:
                    names = {str(v) for v in arg.vals}
                    drop |= {k for k in names if k not in chosen(node[key])}
            for key in ("used_method", "used_methods"):
                arg = spec.get(key)
                if key in node and isinstance(arg, self.Arg) and arg.vals is None:
                    # Selector without a list of choices (e.g. evaluation.used_method): when it
                    # names one of the sibling groups, the other groups are the unused methods
                    picked = chosen(node[key])
                    groups = {k for k, v in node.items() if isinstance(v, dict)}
                    if picked & groups:
                        drop |= groups - picked
            out = {}
            for k, v in node.items():
                if isinstance(v, dict) and (k in drop or node.get(f"use_{k}") is False):
                    continue
                if isinstance(v, dict) and v and all_null(v):
                    continue
                out[k] = prune(v, spec.get(k))
            return out

        return {k: prune(v, self.task_args.get(k)) for k, v in cfg.items()}


def dump_yaml(d):
    return yaml.safe_dump(d, sort_keys=False, width=100, allow_unicode=True)


# --------------------------------------------------------------------------------------------
# Tuned config files


def tuned_file(config_dir, dataset, model):
    return os.path.join(config_dir, dataset.lower(), f"tuned_{model}.yml")


def extra_overrides(extra):
    """`--a.b=c` CLI args (but the machine-specific weights path) as a nested dict."""
    out = {}
    for a in extra:
        if a.startswith(WEIGHTS_ARG) or not a.startswith("--") or "=" not in a:
            continue
        path, value = a[2:].split("=", 1)
        node = out
        *parents, key = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[key] = yaml.safe_load(value)
    return out


def deep_merge(a, b):
    for k, v in b.items():
        a[k] = deep_merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


GENERATED_MARK = "Generated by scripts/leaderboard/build_leaderboard.py from the sweeps"


def write_tuned_file(path, header, overrides):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = dump_yaml(overrides)
    text = "".join(f"# {line}".rstrip() + "\n" for line in header) + body
    old = open(path).read() if os.path.exists(path) else None
    if old != text:
        with open(path, "w") as f:
            f.write(text)
    return old != text


def fmt_hp(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------------------------
# Metadata


def env_versions(results, codes):
    """PIDSMaker version of the code snapshots and torch/PyG/CUDA/Python versions of the env of
    the runs, from `env.json` (written by sync_results.py) or else from `code_<sha>/` and
    `envs/pids-up/` in the sweep folder."""
    env_file = os.path.join(results, "env.json")
    if os.path.exists(env_file):
        return json.load(open(env_file))
    version = None
    for c in codes:
        pp = os.path.join(results, f"code_{c}", "pyproject.toml")
        if os.path.exists(pp):
            m = re.search(r'^version\s*=\s*"([^"]+)"', open(pp).read(), re.M)
            version = m and m.group(1)
    if version is None:
        m = re.search(r'^version\s*=\s*"([^"]+)"', open(os.path.join(REPO, "pyproject.toml")).read(), re.M)
        version = m and m.group(1)
    pkgs, python = {}, None
    for d in glob.glob(os.path.join(results, "envs", "pids-up", "lib", "python3.*", "site-packages",
                                    "*.dist-info")):
        m = re.match(r"(torch|torch_geometric)-(.+)\.dist-info$", os.path.basename(d))
        if m:
            pkgs[m.group(1)] = m.group(2)
            v = re.search(r"python(3\.\d+)", d).group(1)
            python = max(python or v, v, key=len)  # python3.11, not its python3.1 symlink
    torch = pkgs.get("torch")
    cuda = None
    if torch and "+cu" in torch:
        cu = torch.split("+cu")[1]
        cuda, torch = f"{cu[:-1]}.{cu[-1]}", torch.split("+")[0]
    return {"pidsmaker": version, "torch": torch, "cuda": cuda, "pyg": pkgs.get("torch_geometric"),
            "python": python}


def metadata(results, jobs, state, summaries, gpu):
    codes = sorted({j["code"] for j in jobs if j["id"] in summaries} or {j["code"] for j in jobs})
    env = env_versions(results, codes)
    ends = []
    for s in summaries.values():
        end = state.get(s["job_id"], {}).get("end")
        if end is None:  # no state: when the summary was collected
            end = os.path.getmtime(os.path.join(results, "collected", f"{s['job_id']}.json"))
        ends.append(end)
    last = max(ends) if ends else None
    return {
        "pidsmaker": env["pidsmaker"], "commit": codes[-1] if codes else None, "commits": codes,
        "torch": env["torch"], "cuda": env["cuda"], "pyg": env["pyg"], "python": env["python"],
        "gpu": gpu, "last_result": last and dt.datetime.fromtimestamp(last).strftime("%Y-%m-%d"),
        "generated": dt.date.today().isoformat(),
        "repo": "https://github.com/ubc-provenance/PIDSMaker",
    }


# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=RESULTS,
                    help="Folder of the results: the copy in this repo (default, see sync_results.py), "
                         "or the folder of the sweeps (jobs.json, collected/, ...)")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "docs", "assets", "leaderboard"),
                    help="Folder of the data files of the page")
    ap.add_argument("--config-dir", default=os.path.join(REPO, "config", "tuned_baselines"),
                    help="Folder of the tuned configs (`--tuned`)")
    ap.add_argument("--gpu", default="NVIDIA A100 80GB", help="GPU of the runs, shown on the page")
    ap.add_argument("--no-collect", action="store_true",
                    help="Do not run harness/collect.py first (use the summaries already collected)")
    ap.add_argument("--no-tuned-files", action="store_true", help="Do not write config/tuned_baselines/")
    ap.add_argument("--datasets", default=",".join(DATASETS),
                    help="Comma-separated datasets of the leaderboard (default: %(default)s)")
    opts = ap.parse_args()
    datasets = list(dict.fromkeys(d.strip() for d in opts.datasets.split(",") if d.strip()))
    results = os.path.abspath(opts.results)

    collect = os.path.join(results, "harness", "collect.py")
    if not opts.no_collect and os.path.exists(collect):
        print("Collecting the summaries of finished jobs (harness/collect.py) ...")
        r = subprocess.run([sys.executable, collect], capture_output=True, text=True)
        print("  " + (r.stdout.strip() or r.stderr.strip().splitlines()[-1] if r.returncode == 0
                      else f"failed ({r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}); "
                      "using the summaries already collected"))

    jobs, state, summaries = load_results(results)
    import tempfile

    resolver = Resolver(tempfile.mkdtemp(prefix="pm_leaderboard_") + "/")
    problems, entries, configs, written, swept = [], {}, {}, [], set()

    def problem(kind, where, msg):
        problems.append({"kind": kind, "where": where, "message": msg})

    # SPIDER hyperparameters do not depend on the results: their tuned files are written for all
    # datasets, from jobs.json
    for job in jobs:
        if board_id(job) != SPIDER or opts.no_tuned_files:
            continue
        ds = job["dataset"]
        args = run_args(job, {"lr": fmt_lr(job["lr"]), "node_hid_dim": job["hid"], "node_out_dim": job["out"]})
        ov = deep_merge({"training": {"lr": fmt_lr(job["lr"]), "node_hid_dim": job["hid"],
                                      "node_out_dim": job["out"]}},
                        extra_overrides(job.get("extra", [])))
        header = [f"Velox with the pretrained SPIDER encoder on {ds}: the hyperparameters of the SPIDER",
                  "paper (not tuned), loaded with `--tuned`. The weights folder is machine-specific: pass",
                  f"`{WEIGHTS_ARG}<weights dir>`.",
                  "Generated by scripts/leaderboard/build_leaderboard.py."]
        path = tuned_file(opts.config_dir, ds, "pretrained_velox")
        if write_tuned_file(path, header, ov):
            written.append(path)

    for job in jobs:
        bid, ds, jid = board_id(job), job["dataset"], job["id"]
        if ds not in datasets:
            continue
        key = f"{bid}/{ds}"
        s = summaries.get(jid)
        status = state.get(jid, {}).get("status", "pending")
        if s is None:
            entries[key] = {"system": bid, "dataset": ds, "status": "running" if status == "running" else "pending"}
            continue
        model = job["system"]
        cfgs = []
        for c in s["configs"]:
            r = c.get("result") or {}
            row = {"name": c["name"], "lr": c["lr"], "node_hid_dim": c["node_hid_dim"],
                   "node_out_dim": c.get("node_out_dim"), "returncode": c["returncode"],
                   "timed_out": c.get("timed_out", False), "wall_min": round(c["wall_s"] / 60, 1),
                   "ok": bool(c.get("result")), **{m: num(r.get(m)) for m in METRICS}}
            cfgs.append(row)
            if c["returncode"] != 0 or c.get("timed_out") or not c.get("result"):
                problem("failed_config", f"{jid}/{c['name']}",
                        f"returncode {c['returncode']}" + (", timed out" if c.get("timed_out") else "")
                        + ("" if c.get("result") else ", no result"))
            elif num(r.get("adp_score")) is None:
                problem("nan_adp", f"{jid}/{c['name']}", "adp_score is NaN or missing")
        by_name = {c["name"]: c for c in cfgs}
        best, default = by_name.get(s.get("best")), by_name.get(s["default"])
        if best is None or best["adp_score"] is None:
            # Runs that finished without an adp_score (e.g. time-window evaluation), or that failed
            no_adp = any(c["ok"] for c in cfgs)
            entries[key] = {"system": bid, "dataset": ds, "status": "no_adp" if no_adp else "failed",
                            "job": jid, "configs": cfgs, "machine": s.get("machine")}
            problem("no_score", jid, "the runs finished without an adp_score" if no_adp
                    else "every config failed")
            continue
        if len(s["configs"]) < (1 if bid == SPIDER else 5):
            problem("incomplete_sweep", jid, f"{len(s['configs'])} configs instead of 5")

        info = {c["name"]: c for c in s["configs"]}
        best_args = run_args(job, info[best["name"]])
        for name in {best["name"], default["name"] if default else None} - {None}:
            local = cmd_txt_args(results, jid, name)
            if local is not None and local != run_args(job, info[name]):
                problem("cmd_mismatch", f"{jid}/{name}", f"cmd.txt args {local} != {run_args(job, info[name])}")

        best_cfg = resolver.resolve(model, ds, best_args)
        default_cfg = (resolver.resolve(model, ds, run_args(job, info[default["name"]])) if default
                       else resolver.resolve(model, ds, job.get("extra", [])))
        hp = {}
        for h in HPARAMS:
            hp[h] = {"default": default_cfg["training"][h], "tuned": best_cfg["training"][h]}
        if bid == SPIDER:  # defaults of pretrained_velox.yml, not those of the run
            base = resolver.resolve(model, ds, [a for a in job.get("extra", []) if a.startswith(WEIGHTS_ARG)])
            for h in HPARAMS:
                hp[h]["default"] = base["training"][h]
            hp["num_epochs"] = {"default": base["training"]["num_epochs"],
                                "tuned": best_cfg["training"]["num_epochs"]}

        # Tuned file of the sweep: the searched hyperparameters of the best config, and the extra args
        tuned_args = ["--tuned"] + [a for a in job.get("extra", []) if a.startswith(WEIGHTS_ARG)]
        if bid != SPIDER and not opts.no_tuned_files:
            tie = default_cfg["training"]["node_out_dim"] == default_cfg["training"]["node_hid_dim"]
            training = {"lr": best["lr"], "node_hid_dim": best["node_hid_dim"]}
            if tie:
                training["node_out_dim"] = best_cfg["training"]["node_out_dim"]
            ov = deep_merge({"training": training}, extra_overrides(job.get("extra", [])))
            kept = best["name"] == s["default"]
            name = SYSTEMS.get(bid, (bid,))[0]
            d = default_cfg["training"]
            header = [
                f"Tuned hyperparameters of {name} on {ds}, loaded with `--tuned`"
                + (" (the default config won)." if kept else "."),
                f"Best of {len(cfgs)} configs by adp_score: lr x{{0.1, 1, 10}} of the default, then node_hid_dim",
                "x{0.5, 2} at the best lr" + (" (node_out_dim follows)" if tie else "")
                + f". Defaults: lr={fmt_hp(d['lr'])}, node_hid_dim={d['node_hid_dim']}"
                + ("" if tie else f", node_out_dim={d['node_out_dim']}") + ".",
                f"adp_score {best['adp_score']:.3f} (default config: "
                f"{default['adp_score']:.3f})." if default and default["adp_score"] is not None
                else f"adp_score {best['adp_score']:.3f}.",
                f"{GENERATED_MARK}; edits are overwritten.",
            ]
            path = tuned_file(opts.config_dir, ds, model)
            swept.add(os.path.abspath(path))
            if write_tuned_file(path, header, ov):
                written.append(path)
        # The tuned file must reproduce the best run
        if not opts.no_tuned_files and os.path.exists(tuned_file(opts.config_dir, ds, model)):
            if resolver.resolve(model, ds, tuned_args) != best_cfg:
                problem("tuned_mismatch", key, f"`{model} {ds} --tuned` does not resolve to the best run's config")

        eff = resolver.effective(best_cfg)
        text = dump_yaml(eff)
        for a in job.get("extra", []):
            if a.startswith(WEIGHTS_ARG):
                text = text.replace(a[len(WEIGHTS_ARG):].rstrip("/"), WEIGHTS_PLACEHOLDER)
        tuned_yml = open(tuned_file(opts.config_dir, ds, model)).read() if os.path.exists(
            tuned_file(opts.config_dir, ds, model)) else None
        configs[key] = {"effective": text, "tuned_file": tuned_yml,
                        "tuned_path": os.path.relpath(tuned_file(opts.config_dir, ds, model), REPO)}

        weights = [f"{WEIGHTS_ARG}{WEIGHTS_PLACEHOLDER}" for a in job.get("extra", []) if a.startswith(WEIGHTS_ARG)]
        explicit = [a for a in best_args if not a.startswith(WEIGHTS_ARG)] + weights
        entries[key] = {
            "system": bid, "dataset": ds, "status": "done", "job": jid, "model": model,
            "machine": s.get("machine"), "code": job["code"], "best": best["name"],
            "default": s["default"], "default_kept": best["name"] == s["default"],
            "tuned": bid != SPIDER, "best_metrics": best, "default_metrics": default,
            "gain": round(best["adp_score"] - default["adp_score"], 4) if default and default["adp_score"] is not None else None,
            "hp": hp, "configs": cfgs, "extra": [a for a in job.get("extra", []) if not a.startswith(WEIGHTS_ARG)],
            "cmd": " ".join(["pidsmaker", model, ds, "--tuned", *weights]),
            "cmd_explicit": " ".join(["pidsmaker", model, ds, *explicit]),
            "wall_total_min": round(s.get("wall_s", 0) / 60, 1),
        }

    # Tuned files generated earlier for a sweep that has no result any more
    removed = []
    if not opts.no_tuned_files:
        for path in glob.glob(os.path.join(opts.config_dir, "*", "tuned_*.yml")):
            if os.path.abspath(path) not in swept and GENERATED_MARK in open(path).read():
                os.remove(path)
                removed.append(path)

    systems = []
    for bid in dict.fromkeys(board_id(j) for j in jobs):
        name, fam = SYSTEMS.get(bid, (bid, "prov"))
        mine = [e for e in entries.values() if e["system"] == bid]
        if any(e["status"] == "done" for e in mine):
            no_adp = None
        elif any(e["status"] == "no_adp" for e in mine):
            no_adp = "its runs finished without an adp_score"
        elif not any(e["status"] == "failed" for e in mine):
            no_adp = NO_ADP_SCORE.get(bid)
        else:
            no_adp = None
        systems.append({"id": bid, "name": name, "family": fam, "model": "pretrained_velox" if bid == SPIDER else bid,
                        "tuned": bid != SPIDER, "no_adp": no_adp})

    meta = metadata(results, jobs, state, summaries, opts.gpu)
    data = {"meta": meta, "datasets": datasets, "systems": systems, "entries": entries,
            "search": {"lr_factors": LR_FACTORS, "width_factors": WIDTH_FACTORS, "metric": "adp_score",
                       "tiebreak": "discrimination"},
            "problems": problems}
    os.makedirs(opts.out, exist_ok=True)
    with open(os.path.join(opts.out, "leaderboard.json"), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    with open(os.path.join(opts.out, "configs.json"), "w") as f:
        json.dump(configs, f, separators=(",", ":"))
    with open(os.path.join(opts.out, "leaderboard.csv"), "w", newline="") as f:
        cols = ["system", "dataset", "best_config", "default_kept", "lr", "node_hid_dim", "node_out_dim",
                "default_lr", "default_node_hid_dim", "default_node_out_dim", "default_adp_score", "adp_gain",
                *METRICS, "wall_min", "command"]
        w = csv.writer(f)
        w.writerow(cols)
        for e in entries.values():
            if e["status"] != "done":
                continue
            b, d = e["best_metrics"], e["default_metrics"] or {}
            w.writerow([e["system"], e["dataset"], e["best"], e["default_kept"],
                        *[e["hp"][h]["tuned"] for h in HPARAMS], *[e["hp"][h]["default"] for h in HPARAMS],
                        d.get("adp_score"), e["gain"] if e["gain"] is None else round(e["gain"], 4),
                        *[b[m] for m in METRICS], b["wall_min"], e["cmd"]])

    done = [e for e in entries.values() if e["status"] == "done"]
    print(f"{len(done)} results of {len({e['system'] for e in done})} systems "
          f"({sum(e['status'] == 'running' for e in entries.values())} running, "
          f"{sum(e['status'] == 'pending' for e in entries.values())} pending, "
          f"{sum(e['status'] == 'failed' for e in entries.values())} failed, "
          f"{sum(e['status'] == 'no_adp' for e in entries.values())} without adp_score)")
    print(f"Wrote {os.path.relpath(opts.out, REPO)}/{{leaderboard.json,configs.json,leaderboard.csv}}")
    if written:
        print(f"Wrote {len(written)} tuned configs:")
        for p in written:
            print(f"  {os.path.relpath(p, REPO)}")
    for p in removed:
        print(f"Removed {os.path.relpath(p, REPO)} (generated for a sweep without results)")
    if problems:
        print(f"{len(problems)} problems in the results (shown on the page):")
        for p in problems:
            print(f"  [{p['kind']}] {p['where']}: {p['message']}")
    if any(p["kind"] in ("tuned_mismatch", "cmd_mismatch") for p in problems):
        sys.exit(1)


if __name__ == "__main__":
    main()
