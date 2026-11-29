"""Copies the results of the hyperparameter sweeps into this repo, so that the leaderboard can be
rebuilt (`build_leaderboard.py`) and the docs served from the repo alone.

    python scripts/leaderboard/sync_results.py --from /home/artifacts/bench_docs/tuning

From the folder of the sweeps, it first runs `harness/collect.py` (unless `--no-collect`), which
fetches the summary of every finished job from all machines, then writes:
- scripts/leaderboard/results/jobs.json and state.json: the jobs and their status;
- scripts/leaderboard/results/collected/<job>.json: the summary of each finished job (configs,
  metrics of their best epoch, wall times);
- scripts/leaderboard/results/env.json: the PIDSMaker version of the code the jobs ran and the
  torch, PyG, CUDA and Python versions of their env.

Validation runs (`val_*` jobs) are left out. Summaries of jobs that are no longer in the sweeps
are removed.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_leaderboard import RESULTS, env_versions  # noqa: E402  (env_versions: pidsmaker.benchmark.leaderboard)


def keep(job_id):
    return not job_id.startswith("val_")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="src", default="/home/artifacts/bench_docs/tuning",
                    help="Folder of the sweeps (default: %(default)s)")
    ap.add_argument("--no-collect", action="store_true",
                    help="Do not run harness/collect.py first (use the summaries already collected)")
    opts = ap.parse_args()
    src = os.path.abspath(opts.src)

    collect = os.path.join(src, "harness", "collect.py")
    if not opts.no_collect and os.path.exists(collect):
        print("Collecting the summaries of finished jobs (harness/collect.py) ...")
        subprocess.run([sys.executable, collect], check=True)

    jobs = [j for j in json.load(open(os.path.join(src, "jobs.json"))) if keep(j["id"])]
    state = json.load(open(os.path.join(src, "state.json")))
    state = {k: v for k, v in state.items() if keep(k)}
    os.makedirs(os.path.join(RESULTS, "collected"), exist_ok=True)
    for name, data in (("jobs.json", jobs), ("state.json", state)):
        with open(os.path.join(RESULTS, name), "w") as f:
            json.dump(data, f, indent=1)

    ids = {j["id"] for j in jobs}
    copied = 0
    for p in glob.glob(os.path.join(src, "collected", "*.json")):
        jid = os.path.basename(p)[: -len(".json")]
        if jid in ids:
            shutil.copy2(p, os.path.join(RESULTS, "collected", os.path.basename(p)))
            copied += 1
    for p in glob.glob(os.path.join(RESULTS, "collected", "*.json")):
        if os.path.basename(p)[: -len(".json")] not in ids:
            os.remove(p)

    codes = sorted({j["code"] for j in jobs})
    with open(os.path.join(RESULTS, "env.json"), "w") as f:
        json.dump(env_versions(src, codes), f, indent=1)

    print(f"{len(jobs)} jobs, {copied} summaries -> {os.path.relpath(RESULTS, os.getcwd())}/")


if __name__ == "__main__":
    main()
