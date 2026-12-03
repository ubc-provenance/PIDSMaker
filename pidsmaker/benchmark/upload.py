"""Publishes the best config of every job of a benchmark to a Hugging Face model repository:
its weights, resolved config, command, metrics, score distribution and versions (the bundles
written by the runner in <out>/best/<dataset>/<system>/, see runner.bundle_best).

The repository mirrors <out>/best/: one folder per dataset and system, and a README that lists
them. When the spec of the benchmark has a `version`, they go into the folder `v<version>/` of
the repository, and the README at its root lists the versions: the results of each version of a
leaderboard stay available. The upload is one commit; the repository and its commit are recorded
in <out>/hf.json, which the leaderboard uses to link each result to its weights.

The text files of the bundles are published without the paths of the machines that ran them
(see `scrub`): the folders of the artifacts, of the PIDSMaker clone, of the datasets and of the
SPIDER weights are replaced with placeholders.
"""

import getpass
import glob
import json
import os
import re
import time

# Paths of the machines of the runs in the text files of the bundles, and their placeholders.
# `weights_path` (the folder of the SPIDER weights) uses the placeholder of the leaderboard page.
PATH_RULES = [
    (re.compile(r"((?<![\w])weights_path(?:=|:[ \t]*))/[^\s'\"]+"), r"\1<weights dir>"),
    (re.compile(r"((?<![\w])datasets_dir(?:=|:[ \t]*))/[^\s'\"]+"), r"\1<datasets_dir>"),
    (re.compile(r"/[^\s'\"]*/runs/[^/\s'\"]+/artifacts(?=[/\s'\"]|$)", re.M), "<artifact_dir>"),
    (re.compile(r"/[^\s'\"]*/PIDSMaker(?=[/\s'\"]|$)", re.M), "<pidsmaker>"),
    # Any other absolute path in a home or data folder: without the user name
    (re.compile(r"(/(?:home|data\d*|scratch|mnt|Users)/)[^/\s'\"<]+"), r"\1<user>"),
]
TEXT_FILES = ("*.yml", "*.yaml", "*.txt", "*.md", "*.json")


def scrub_text(text):
    for pattern, repl in PATH_RULES:
        text = pattern.sub(repl, text)
    return text


def scrub(best, log=print):
    """Replaces the paths of the machines in the text files of the bundles of <best>/ (in
    place; idempotent). Returns the files that still contain the user name of this machine."""
    changed, leaks = 0, []
    user = getpass.getuser()
    for pattern in TEXT_FILES:
        for p in glob.glob(os.path.join(best, "**", pattern), recursive=True):
            if os.path.islink(p) or os.path.getsize(p) > 50e6:
                continue
            try:
                text = open(p).read()
            except UnicodeDecodeError:
                continue
            new = scrub_text(text)
            if new != text:
                with open(p, "w") as f:
                    f.write(new)
                changed += 1
            if len(user) > 2 and re.search(rf"(?<![\w]){re.escape(user)}(?![\w])", new):
                leaks.append(p)
    if changed:
        log(f"Removed the paths of the machines from {changed} files")
    if leaks:
        log(f"Warning: {len(leaks)} files still name the user `{user}`, e.g. {leaks[0]}")
    return leaks


def bundles(out):
    """Metadata of the bundles of a benchmark folder, by dataset then system."""
    metas = []
    for p in sorted(glob.glob(os.path.join(out, "best", "*", "*", "meta.json"))):
        with open(p) as f:
            meta = json.load(f)
        meta["path"] = os.path.relpath(os.path.dirname(p), os.path.join(out, "best"))
        metas.append(meta)
    return metas


FRONT_MATTER = ["---", "library_name: pidsmaker", "tags:", "- intrusion-detection", "- provenance-graph",
                "- pidsmaker", "---", ""]


def index_readme(metas, repo_id=None, folder=None):
    """README of the models of one benchmark (of one version, in `folder`)."""
    def score(m):
        s = m.get("score")
        if not isinstance(s, (int, float)):
            return "n/a"
        std = m.get("score_std")
        return f"{s:.3f}" + (f" ± {std:.3f}" if isinstance(std, (int, float)) else "")

    prefix = f"{folder}/" if folder else ""
    commits = sorted({m["environment"].get("commit") for m in metas if m.get("environment")} - {None})
    lines = ([] if folder else FRONT_MATTER) + [
        f"# PIDSMaker benchmark: best models{f' ({folder})' if folder else ''}",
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
        + f" --include '{prefix}<dataset>/<system>/*' --local-dir <dir>`.",
        "",
    ]
    return "\n".join(lines)


def versions_readme(repo_id, versions, latest):
    """README at the root of a repository with one folder per version of a leaderboard."""
    lines = FRONT_MATTER + [
        "# PIDSMaker leaderboard: best models",
        "",
        "The best config of each system on each dataset of the "
        "[PIDSMaker leaderboard](https://ubc-provenance.github.io/PIDSMaker/guide/leaderboard/), "
        "with its weights, resolved config, command, metrics and score distribution. Each version "
        "of the leaderboard has its folder, which lists its models; the results of a version do "
        "not change once it is complete.",
        "",
        "| Version | Folder |",
        "|---|---|",
    ]
    for v in sorted(versions, key=lambda v: int(v[1:]), reverse=True):
        lines.append(f"| {v}{' (latest)' if v == latest else ''} | [`{v}/`]({v}/) |")
    lines += [
        "",
        f"Download one model with `hf download {repo_id} --include '{latest}/<dataset>/<system>/*' "
        "--local-dir <dir>`.",
        "",
    ]
    return "\n".join(lines)


def upload(out, repo_id, private=False, revision=None, dry_run=False, token=None, version="spec", log=print):
    """Uploads the bundles of <out>/best/ to `repo_id` (into `v<version>/` with a version: by
    default, the `version` of the spec of the jobs)."""
    out = os.path.abspath(out)
    metas = bundles(out)
    if not metas:
        raise SystemExit(f"No bundle in {out}/best/: run the benchmark first (bundles are written at "
                         "the end of each job).")
    if version == "spec":
        from pidsmaker.benchmark.spec import spec_version

        jobs = os.path.join(out, "jobs.json")
        version = spec_version(json.load(open(jobs))) if os.path.exists(jobs) else None
    folder = f"v{version}" if version else None
    best = os.path.join(out, "best")
    scrub(best, log=log)
    with open(os.path.join(best, "README.md"), "w") as f:
        f.write(index_readme(metas, repo_id, folder))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(best) for f in fs)
    log(f"{len(metas)} models ({size / 1e9:.2f} GB) from {best}/ -> huggingface.co/{repo_id}"
        + (f"/{folder}" if folder else "") + (" (private)" if private else ""))
    for m in metas:
        log(f"  {m['path']}: {m['config']}, {len(m.get('weights', []))} weight files")
    if dry_run:
        log("Dry run: nothing uploaded.")
        return None

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=best, repo_id=repo_id, repo_type="model", revision=revision, path_in_repo=folder,
        commit_message=f"PIDSMaker benchmark{f' {folder}' if folder else ''}: {len(metas)} models",
    )
    if folder:  # the README of the root lists the versions
        from huggingface_hub.hf_api import RepoFolder

        tree = api.list_repo_tree(repo_id, repo_type="model", revision=revision)
        versions = {e.path for e in tree if isinstance(e, RepoFolder) and re.fullmatch(r"v\d+", e.path)} | {folder}
        latest = max(versions, key=lambda v: int(v[1:]))
        readme = versions_readme(repo_id, versions, latest)
        try:
            current = open(api.hf_hub_download(repo_id, "README.md", revision=revision)).read()
        except Exception:  # noqa: BLE001
            current = None
        if readme != current:
            api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=repo_id,
                            repo_type="model", revision=revision, commit_message=f"Versions of the leaderboard ({latest} latest)")
    record = {"repo": repo_id, "revision": revision or "main", "path": folder, "commit": getattr(info, "oid", None),
              "url": f"https://huggingface.co/{repo_id}", "date": time.strftime("%Y-%m-%d"),
              "models": [m["path"] for m in metas]}
    with open(os.path.join(out, "hf.json"), "w") as f:
        json.dump(record, f, indent=1)
    log(f"Uploaded: {getattr(info, 'commit_url', record['url'])}")
    return record
