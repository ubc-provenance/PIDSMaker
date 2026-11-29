"""Publishes the best config of every job of a benchmark to a Hugging Face model repository:
its weights, resolved config, command, metrics, score distribution and versions (the bundles
written by the runner in <out>/best/<dataset>/<system>/, see runner.bundle_best).

The repository mirrors <out>/best/: one folder per dataset and system, and a README that lists
them. The upload is one commit; the repository and its commit are recorded in <out>/hf.json,
which the leaderboard uses to link each result to its weights.
"""

import glob
import json
import os
import time


def bundles(out):
    """Metadata of the bundles of a benchmark folder, by dataset then system."""
    metas = []
    for p in sorted(glob.glob(os.path.join(out, "best", "*", "*", "meta.json"))):
        with open(p) as f:
            meta = json.load(f)
        meta["path"] = os.path.relpath(os.path.dirname(p), os.path.join(out, "best"))
        metas.append(meta)
    return metas


def index_readme(metas, repo_id=None):
    def score(m):
        s = m.get("score")
        if not isinstance(s, (int, float)):
            return "n/a"
        std = m.get("score_std")
        return f"{s:.3f}" + (f" ± {std:.3f}" if isinstance(std, (int, float)) else "")

    commits = sorted({m["environment"].get("commit") for m in metas if m.get("environment")} - {None})
    lines = [
        "---", "library_name: pidsmaker", "tags:", "- intrusion-detection", "- provenance-graph",
        "- pidsmaker", "---", "",
        "# PIDSMaker benchmark: best models",
        "",
        "The best config of each system on each dataset of a "
        "[PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) benchmark (`pidsmaker benchmark`), "
        "with its weights, resolved config, command, metrics and score distribution. Each folder "
        "has a README with the versions and how to reproduce or reuse it.",
        "",
        f"PIDSMaker commit(s): {', '.join(f'`{c}`' for c in commits) or 'unknown'}.",
        "",
        "| Dataset | System | Config | Score | Runs | Folder |",
        "|---|---|---|---|---|---|",
    ]
    for m in metas:
        lines.append(f"| {m['dataset']} | {m['system']} | `{m['config']}` | {m['metric']} {score(m)} | "
                     f"{m.get('n_runs', 1)} | [`{m['path']}/`]({m['path']}/) |")
    lines += [
        "",
        "Download one model with `hf download " + (repo_id or "<repo>")
        + " --include '<dataset>/<system>/*' --local-dir <dir>`.",
        "",
    ]
    return "\n".join(lines)


def upload(out, repo_id, private=False, revision=None, dry_run=False, token=None, log=print):
    out = os.path.abspath(out)
    metas = bundles(out)
    if not metas:
        raise SystemExit(f"No bundle in {out}/best/: run the benchmark first (bundles are written at "
                         "the end of each job).")
    best = os.path.join(out, "best")
    with open(os.path.join(best, "README.md"), "w") as f:
        f.write(index_readme(metas, repo_id))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(best) for f in fs)
    log(f"{len(metas)} models ({size / 1e9:.2f} GB) from {best}/ -> huggingface.co/{repo_id}"
        + (" (private)" if private else ""))
    for m in metas:
        log(f"  {m['path']}: {m['config']}, {len(m.get('weights', []))} weight files")
    if dry_run:
        log("Dry run: nothing uploaded.")
        return None

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=best, repo_id=repo_id, repo_type="model", revision=revision,
        commit_message=f"PIDSMaker benchmark: {len(metas)} models",
    )
    record = {"repo": repo_id, "revision": revision or "main", "commit": getattr(info, "oid", None),
              "url": f"https://huggingface.co/{repo_id}", "date": time.strftime("%Y-%m-%d"),
              "models": [m["path"] for m in metas]}
    with open(os.path.join(out, "hf.json"), "w") as f:
        json.dump(record, f, indent=1)
    log(f"Uploaded: {getattr(info, 'commit_url', record['url'])}")
    return record
