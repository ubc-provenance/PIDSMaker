"""`pidsmaker benchmark`: run a benchmark of systems on datasets, follow it, build its leaderboard
and publish its best models (see the "Run a benchmark" page of the docs).

    pidsmaker benchmark run <spec> --out <dir> [--parallel N] [--gpus 0,1] [--run_n_times N] ...
    pidsmaker benchmark status <dir>
    pidsmaker benchmark leaderboard <dir> [--out DIR] [--config-dir DIR]
    pidsmaker benchmark merge <dir> <dir of machine 1> <dir of machine 2> ...
    pidsmaker benchmark upload <dir> --repo <user>/<name> [--private] [--dry-run]
    pidsmaker benchmark specs
"""

import argparse
import os
import signal
import sys
import time

USAGE = """usage: pidsmaker benchmark run <spec> --out <dir> [options]   run (or resume) a benchmark
       pidsmaker benchmark status <dir>                          progress of a benchmark
       pidsmaker benchmark leaderboard <dir> [options]           ranking, tables, tuned configs
       pidsmaker benchmark merge <dir> <dir> ...                 merge the folders of several machines
       pidsmaker benchmark wandb <dir>                           upload its W&B runs (--wandb_project)
       pidsmaker benchmark upload <dir> --repo <user>/<name>     publish the best models to Hugging Face
       pidsmaker benchmark specs                                 list the specs of config/benchmark/

<spec>: a YAML file, or the name of a spec of config/benchmark/ (e.g. `leaderboard`).
Run `pidsmaker benchmark <command> --help` for the options."""


def _list(v):
    return [x.strip() for x in v.split(",") if x.strip()] if v else None


def cmd_run(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark run",
                                 description="Runs the jobs of a spec (one per system and dataset), or resumes them.")
    ap.add_argument("spec", help="YAML spec file, or name of a spec of config/benchmark/ (e.g. leaderboard)")
    ap.add_argument("--out", required=True, help="Output folder of the benchmark (created; reused to resume)")
    ap.add_argument("--parallel", type=int, default=1, help="Configs run at the same time, one GPU process each (default: 1): the configs of a "
                         "stage of a search run together when slots are free")
    ap.add_argument("--gpus", default=None,
                    help="GPUs to use, e.g. 0,1: slot i uses GPU i mod #GPUs (default: all visible GPUs)")
    ap.add_argument("--run_n_times", type=int, default=None,
                    help="Runs each config N times with different seeds and ranks the configs by the mean "
                         "of the metric (adp_score_mean), reporting its std (default: run_n_times of the spec)")
    ap.add_argument("--metric", default=None,
                    help="Metric that selects the best config of each search, e.g. adp_score, discrimination, "
                         "auc, ap, mcc (default: metric of the spec, adp_score)")
    ap.add_argument("--tuned", action="store_true",
                    help="Runs the tuned config of each system (`--tuned`) instead of a search, e.g. with "
                         "--run_n_times to measure its mean and std")
    ap.add_argument("--systems", help="Only these systems of the spec (comma-separated ids)")
    ap.add_argument("--datasets", help="Only these datasets of the spec (comma-separated)")
    ap.add_argument("--shard", default=None,
                    help="i/n: runs only the i-th of n parts of the jobs, to split them over n machines (every n-th "
                         "job, or about the same hours per part with the `costs` of the spec)")
    ap.add_argument("--timeout_h", type=float, default=None, help="Kills a config running longer (hours)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads per job (default: #CPUs / parallel)")
    ap.add_argument("--keep_artifacts", choices=["models", "all", "none"], default="models",
                    help="At the end of a job: keep the models and evaluation outputs (default), all its "
                         "artifacts, or none (the best config is bundled in <out>/best/ in every case)")
    ap.add_argument("--no_scores", action="store_true",
                    help="Does not bundle the scores of the best configs (edge_scores.parquet, node_scores.parquet)")
    ap.add_argument("--wandb_project", default=None,
                    help="Logs each config as a run of this W&B project, <entity>/<project> (or <project>): "
                         "named <job>/<config>, grouped by job, tagged with the system and dataset. Logged "
                         "offline in the run folders; `pidsmaker benchmark wandb <out>` uploads them")
    ap.add_argument("--wandb_online", action="store_true",
                    help="With --wandb_project, logs the runs online as they run instead of offline")
    ap.add_argument("--dry-run", action="store_true", help="Prints the jobs and exits")
    opts = ap.parse_args(argv)

    from pidsmaker.benchmark.runner import Runner, dump_plan, load_spec_and_jobs, shard, write_out
    from pidsmaker.benchmark.spec import SpecError

    try:
        spec, jobs = load_spec_and_jobs(opts.spec, tuned=opts.tuned, run_n_times=opts.run_n_times,
                                        systems=_list(opts.systems), datasets=_list(opts.datasets),
                                        metric=opts.metric)
    except SpecError as e:
        print(f"Invalid spec: {e}", file=sys.stderr)
        return 2
    if not jobs:
        print("No job: check --systems and --datasets against the spec.", file=sys.stderr)
        return 2
    mine = shard(jobs, opts.shard, spec.get("costs")) if opts.shard else jobs
    if opts.dry_run:
        print(dump_plan(mine, opts.out))
        return 0
    gpus = _list(opts.gpus)
    if gpus is None:
        gpus = _visible_gpus()
    write_out(opts.out, spec, jobs)
    runner = Runner(opts.out, mine, parallel=opts.parallel, gpus=gpus, threads=opts.threads,
                    timeout_h=opts.timeout_h, keep_artifacts=opts.keep_artifacts,
                    wandb_project=opts.wandb_project, wandb_online=opts.wandb_online,
                    bundle_scores=not opts.no_scores,
                    log=lambda m: print(f"{time.strftime('%H:%M:%S')}  {m}", flush=True))
    # Ctrl-C and SIGTERM stop the runner cleanly (its configs are killed, the run can be resumed),
    # also when started in the background, where SIGINT is ignored by default
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        failures = runner.run()
    except KeyboardInterrupt:
        return 130
    print(f"\nFinished. Next: pidsmaker benchmark leaderboard {opts.out}")
    for jid, err in failures:
        print(f"  error in {jid}: {err}")
    return 1 if failures else 0


def _visible_gpus():
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip()] or None
    try:
        import torch

        n = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        n = 0
    return [str(i) for i in range(n)] or None


def cmd_status(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark status", description="Progress of a benchmark.")
    ap.add_argument("out", help="Output folder of the benchmark")
    opts = ap.parse_args(argv)

    import json

    from pidsmaker.benchmark.runner import job_states, select_metric

    jobs_file = os.path.join(opts.out, "jobs.json")
    if not os.path.exists(jobs_file):
        print(f"No benchmark in {opts.out} (no jobs.json)", file=sys.stderr)
        return 2
    jobs = json.load(open(jobs_file))
    states = job_states(opts.out, jobs)
    counts = {}
    width = max(len(j["id"]) for j in jobs)
    for j in jobs:
        st = states[j["id"]]
        counts[st["status"]] = counts.get(st["status"], 0) + 1
        detail = ""
        if st["status"] == "done":
            s = st["summary"]
            metric, _ = select_metric(j) if "n_runs" in j else ("adp_score", None)
            best = next((c for c in s["configs"] if c["name"] == s.get("best")), None)
            score = ((best or {}).get("result") or {}).get(metric)
            failed = sum(1 for c in s["configs"] if not c.get("result"))
            detail = (f"best {s.get('best')}" + (f", {metric} {score:.3f}" if isinstance(score, (int, float)) else "")
                      + f", {len(s['configs'])} configs" + (f" ({failed} failed)" if failed else "")
                      + f", {s.get('wall_s', 0) / 60:.0f} min on {s.get('machine')}")
        elif st["status"] == "running":
            since = (time.time() - st["since"]) / 60 if st.get("since") else 0
            detail = f"on {st.get('machine')}, config {st.get('config') or '(preparing)'} for {since:.0f} min"
        elif st["status"] == "interrupted":
            detail = "stopped: the same `run` command resumes it"
        print(f"{j['id']:<{width}}  {st['status']:<11}  {detail}")
    print("\n" + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + f" ({len(jobs)} jobs)")
    return 0


def cmd_leaderboard(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark leaderboard",
                                 description="Builds the leaderboard of a benchmark and the tuned configs of its systems.")
    ap.add_argument("results", help="Output folder of the benchmark")
    ap.add_argument("--out", default=None,
                    help="Folder of the leaderboard files (default: <results>/leaderboard/); "
                         "docs/docs/assets/leaderboard/ shows it on the leaderboard page of the docs")
    ap.add_argument("--config-dir", default=None,
                    help="Folder of the tuned configs (default: <results>/tuned_baselines/); "
                         "config/tuned_baselines/ makes them the configs loaded by `--tuned`")
    ap.add_argument("--datasets", help="Datasets of the leaderboard, in order (default: those of the jobs)")
    ap.add_argument("--metric", default=None,
                    help="Metric that ranks the systems, e.g. adp_score, discrimination, auc, ap, mcc "
                         "(default: the metric that selected the configs, adp_score)")
    ap.add_argument("--gpu", default=None, help="GPU of the runs, shown on the page (default: recorded)")
    ap.add_argument("--version", type=int, default=None,
                    help="Version of the leaderboard (default: the `version` of the spec of the jobs, if any): the files go into <out>/v<version>/, listed in <out>/versions.json")
    opts = ap.parse_args(argv)

    from pidsmaker.benchmark.leaderboard import build, ranking_table

    out = opts.out or os.path.join(opts.results, "leaderboard")
    config_dir = opts.config_dir or os.path.join(opts.results, "tuned_baselines")
    data, problems = build(opts.results, out, config_dir=config_dir, datasets=_list(opts.datasets), gpu=opts.gpu,
                           rank_metric=opts.metric, version=opts.version or "spec")
    print("\n" + ranking_table(data))
    return 1 if any(p["kind"] == "tuned_mismatch" for p in problems) else 0


def cmd_merge(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark merge",
                                 description="Merges the folders of a benchmark run on several machines (--shard) into one.")
    ap.add_argument("out", help="Folder to merge into (created if needed)")
    ap.add_argument("sources", nargs="+", help="Benchmark folders to merge (copied from the machines first, e.g. "
                                               "with `rsync -a --exclude artifacts host:bench/ bench_host/`)")
    ap.add_argument("--artifacts", action="store_true", help="Also copies the artifacts of the jobs")
    opts = ap.parse_args(argv)

    from pidsmaker.benchmark.runner import merge

    merge(opts.out, opts.sources, artifacts=opts.artifacts)
    print(f"Next: pidsmaker benchmark leaderboard {opts.out}")
    return 0


def cmd_wandb(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark wandb",
                                 description="Uploads the W&B runs of a benchmark (logged offline with --wandb_project), "
                                             "tags the best and default config of each job, and records their URLs "
                                             "for the leaderboard.")
    ap.add_argument("results", help="Output folder of the benchmark")
    ap.add_argument("--version", type=int, default=None,
                    help="Version of the leaderboard (default: the `version` of the spec of the jobs, if any): every run is tagged v<version>")
    ap.add_argument("--keep_paths", action="store_true",
                    help="Uploads the runs as they were logged. By default, they are uploaded without the paths, "
                         "hostnames and user names of the machines that ran them")
    ap.add_argument("--project", default=None,
                    help="Uploads the runs to this project (default: the project they were logged to)")
    ap.add_argument("--again", action="store_true",
                    help="Uploads and tags again the runs already uploaded, e.g. to another --project")
    ap.add_argument("--workers", type=int, default=8, help="Runs uploaded in parallel (default: 8)")
    opts = ap.parse_args(argv)

    from pidsmaker.benchmark.runner import sync_wandb

    sync_wandb(opts.results, version=opts.version or "spec", keep_paths=opts.keep_paths,
               project=opts.project, again=opts.again, workers=opts.workers)
    print(f"Rebuild the leaderboard to link the runs: pidsmaker benchmark leaderboard {opts.results}")
    return 0


def cmd_upload(argv):
    ap = argparse.ArgumentParser(prog="pidsmaker benchmark upload",
                                 description="Publishes the best config of every job (weights, config, command, "
                                             "metrics, score distribution, versions) to a Hugging Face model repository.")
    ap.add_argument("results", help="Output folder of the benchmark")
    ap.add_argument("--repo", required=True, help="Hugging Face repository, <user or org>/<name> (created if needed)")
    ap.add_argument("--private", action="store_true", help="Creates the repository as private")
    ap.add_argument("--revision", default=None, help="Branch to upload to (default: main)")
    ap.add_argument("--dry-run", action="store_true", help="Lists what would be uploaded")
    ap.add_argument("--version", type=int, default=None,
                    help="Version of the leaderboard (default: the `version` of the spec of the jobs, if any): the models go into the folder v<version>/ of the repository")
    opts = ap.parse_args(argv)

    from pidsmaker.benchmark.upload import upload

    upload(opts.results, opts.repo, private=opts.private, revision=opts.revision, dry_run=opts.dry_run,
           version=opts.version or "spec")
    if not opts.dry_run:
        print(f"Rebuild the leaderboard to link the weights: pidsmaker benchmark leaderboard {opts.results}")
    return 0


def cmd_specs(argv):
    from pidsmaker.benchmark.spec import SPEC_DIR, load_spec

    for f in sorted(os.listdir(SPEC_DIR)):
        if not f.endswith(".yml"):
            continue
        spec = load_spec(os.path.join(SPEC_DIR, f))
        n = sum(len(s["datasets"]) for s in spec["systems"].values())
        desc = spec.get("description") or ""
        print(f"{f[:-4]:<14} {len(spec['systems'])} systems x {len(spec['datasets'])} datasets = {n} jobs. {desc}".rstrip())
    print(f"\n({SPEC_DIR})")
    return 0


COMMANDS = {"run": cmd_run, "status": cmd_status, "leaderboard": cmd_leaderboard, "merge": cmd_merge,
            "wandb": cmd_wandb, "upload": cmd_upload, "specs": cmd_specs}


def load_env_keys(keys=("WANDB_API_KEY", "HF_TOKEN")):
    """Sets the API keys not in the environment from a `.env` file (KEY=value lines) in the working
    directory or the PIDSMaker folder, e.g. the W&B key of the runs and of `wandb` sync."""
    from pidsmaker.config.pipeline import ROOT_PROJECT_PATH

    for path in (os.path.join(os.getcwd(), ".env"), os.path.join(str(ROOT_PROJECT_PATH), ".env")):
        if not os.path.isfile(path):
            continue
        for line in open(path):
            k, sep, v = line.strip().partition("=")
            k = k.removeprefix("export ").strip()
            if sep and k in keys and not os.environ.get(k):
                os.environ[k] = v.strip().strip("'\"")


def main(argv):
    load_env_keys()
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(USAGE)
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    return COMMANDS[argv[0]](argv[1:])
