"""Builds the leaderboard of the docs (docs/docs/guide/leaderboard.md) from the results of the
sweeps, and writes the tuned configs loaded by `--tuned` (config/tuned_baselines/).

    python scripts/leaderboard/build_leaderboard.py

By default, the results are those copied into this repo, in scripts/leaderboard/results/ (by
`sync_results.py`): the leaderboard is rebuilt from the repo alone. `--results <folder>` reads
another results folder, e.g. that of `pidsmaker benchmark run`.

This is `pidsmaker benchmark leaderboard` (pidsmaker/benchmark/leaderboard.py, which documents
the results folder) with the paths and datasets of the docs.
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)  # this checkout of PIDSMaker, not an installed one

from pidsmaker.benchmark.leaderboard import build, env_versions  # noqa: E402,F401

# The results of the sweeps, copied into the repo by sync_results.py
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Datasets of the leaderboard, in the order of the page: one ladder per dataset, and the mean
# over all of them. Override with --datasets.
DATASETS = ["CADETS_E3", "THEIA_E3", "CLEARSCOPE_E3", "CLEARSCOPE_E5", "THEIA_E5",
            "optc_h051", "optc_h201", "optc_h501", "ATLASV2_EDR"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=RESULTS,
                    help="Folder of the results: the copy in this repo (default, see sync_results.py), "
                         "or the folder of a benchmark")
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "docs", "assets", "leaderboard"),
                    help="Folder of the data files of the page")
    ap.add_argument("--config-dir", default=os.path.join(REPO, "config", "tuned_baselines"),
                    help="Folder of the tuned configs (`--tuned`)")
    ap.add_argument("--gpu", default="NVIDIA A100 80GB", help="GPU of the runs, shown on the page")
    ap.add_argument("--no-tuned-files", action="store_true", help="Do not write config/tuned_baselines/")
    ap.add_argument("--datasets", default=",".join(DATASETS),
                    help="Comma-separated datasets of the leaderboard (default: %(default)s)")
    opts = ap.parse_args()
    datasets = list(dict.fromkeys(d.strip() for d in opts.datasets.split(",") if d.strip()))
    _, problems = build(opts.results, opts.out, config_dir=None if opts.no_tuned_files else opts.config_dir,
                        datasets=datasets, gpu=opts.gpu, generator="scripts/leaderboard/build_leaderboard.py")
    if any(p["kind"] in ("tuned_mismatch", "cmd_mismatch") for p in problems):
        sys.exit(1)


if __name__ == "__main__":
    main()
