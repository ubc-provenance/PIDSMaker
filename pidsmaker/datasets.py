"""Downloads the datasets of PIDSMaker from Hugging Face.

    pidsmaker download CADETS_E3 THEIA_E3      # or: pidsmaker download all
    pidsmaker download --list                  # available datasets, sizes, downloaded or not

    from pidsmaker.datasets import download
    download("CADETS_E3")

Datasets are Parquet files (see `pidsmaker/utils/database.py`), stored in
`<datasets_dir>/<database>/`, with `datasets_dir` the `--datasets_dir` argument, else
$PIDSMAKER_DATASETS_DIR, else ~/.cache/pidsmaker/datasets. They are downloaded from a dataset
repository of Hugging Face with one folder per database (`<database>/manifest.json` and
`<database>/<table>/part-*.parquet`): $PIDSMAKER_HF_REPO, else `pidsmaker/datasets`.
A run downloads its dataset when it first opens it (`init_database_connection`), if it is
missing, unless $PIDSMAKER_AUTO_DOWNLOAD is `0`.

Versions: each release of the repository is a tag `v<N>` (`RELEASES`), and the manifest of a
dataset changed by release N has `"version": N` (none: version 1). `pidsmaker download X
--version N` downloads a dataset as it was in release N, and pins it: runs use it as it is. A
copy of an older version that is not pinned is updated by the next run (only its changed files
are downloaded), or stops the run when $PIDSMAKER_AUTO_DOWNLOAD is `0`.
"""

import argparse
import json
import os
import sys
import time

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG
from pidsmaker.utils.database import DEFAULT_DATASETS_DIR

DEFAULT_HF_REPO = "pidsmaker/datasets"

# Size on disk of each database (GB), shown before downloads
DATABASE_SIZES_GB = {
    "PROVENANCE_BENIGN": 0.002,
    "atlasv2_edr": 0.16,
    "cadets_e3": 1.3,
    "cadets_e5": 32.9,
    "carbanakv2_edr": 1.1,
    "clearscope_e3": 0.51,
    "clearscope_e5": 5.0,
    "fivedirections_e3": 2.3,
    "fivedirections_e5": 30.3,
    "lanl": 0.40,
    "optc_051": 1.3,
    "optc_201": 1.6,
    "optc_501": 1.2,
    "optc_net": 11.8,
    "theia_e3": 0.71,
    "theia_e5": 3.9,
    "trace_e3": 9.4,
    "trace_e5": 74.3,
}


# Releases of the datasets: each is the tag `v<N>` of the repository
RELEASES = {
    1: "First release (November 2026)",
    2: "CLEARSCOPE_E3, CLEARSCOPE_E5 and TRACE_E3: the remote address and port of their netflows "
    "(dst_addr, dst_port of netflow_node_table), which were the first two characters of the "
    "UUID of each netflow in version 1 (December 2026)",
}
LATEST_RELEASE = max(RELEASES)
# Releases that changed the files of a dataset (all the others are as in release 1)
CHANGED_IN = {"clearscope_e3": [2], "clearscope_e5": [2], "trace_e3": [2]}
# Written in the folder of a dataset downloaded with `--version N`: its release, kept by runs
PIN_FILE = ".pinned_version"


def hf_repo():
    return os.environ.get("PIDSMAKER_HF_REPO") or DEFAULT_HF_REPO


def release_tag(release):
    return f"v{release}"


def dataset_version(database, release=None):
    """Version of a dataset in a release (default: the latest): the last release that changed
    its files, or 1."""
    release = LATEST_RELEASE if release is None else release
    return max([1] + [r for r in CHANGED_IN.get(database, []) if r <= release])


def check_release(release):
    if release not in RELEASES:
        raise ValueError(
            f"No version {release} of the datasets (versions: {', '.join(map(str, RELEASES))})"
        )


def _manifest(database, datasets_dir=None):
    path = os.path.join(get_datasets_dir(datasets_dir), database, "manifest.json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def local_version(database, datasets_dir=None):
    """Version of the downloaded copy of a dataset: the `version` of its manifest, 1 for a copy
    of the first release (exported from the databases of PIDSMaker: `"source": "postgres"`);
    None when it is missing or built with the preprocessing scripts."""
    manifest = _manifest(database, datasets_dir)
    if manifest is None:
        return None
    if "version" in manifest:
        return int(manifest["version"])
    return 1 if manifest.get("source") == "postgres" else None


def pinned_release(database, datasets_dir=None):
    """The release of a dataset downloaded with `--version`, or None."""
    path = os.path.join(get_datasets_dir(datasets_dir), database, PIN_FILE)
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def expected_version(database, datasets_dir=None):
    """Version of a dataset that runs use: that of its pinned release, else the latest."""
    return dataset_version(database, pinned_release(database, datasets_dir))


def outdated(database, datasets_dir=None):
    """True when the downloaded copy of a dataset is older than the version runs use."""
    local = local_version(database, datasets_dir)
    return local is not None and local < expected_version(database, datasets_dir)


def run_dataset_version(cfg):
    """Version of the dataset that the run of `cfg` uses (see `expected_version`): part of the
    hash of its graphs when > 1, so that graphs built from another version are not reused."""
    from pidsmaker.utils.database import database_name

    return expected_version(database_name(cfg), getattr(cfg.database, "datasets_dir", None))


def get_datasets_dir(datasets_dir=None):
    return datasets_dir or os.environ.get("PIDSMAKER_DATASETS_DIR") or DEFAULT_DATASETS_DIR


def dataset_names():
    """Names of the datasets (as passed to the framework, e.g. CADETS_E3)."""
    return list(DATASET_DEFAULT_CONFIG.keys())


def resolve_database(name):
    """Database of a dataset, from its name (e.g. CADETS_E3 or cadets_e3, case-insensitive) or
    the name of its database (e.g. optc_051 for optc_h051)."""
    for dataset, config in DATASET_DEFAULT_CONFIG.items():
        if name.lower() in (dataset.lower(), config["database"].lower()):
            return config["database"]
    raise ValueError(f"Unknown dataset {name}. Available datasets: {', '.join(dataset_names())}")


def repo_databases(repo_id=None, revision=None):
    """Databases of the Hugging Face repository (its folders), in the order of the datasets."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFolder

    entries = HfApi().list_repo_tree(repo_id or hf_repo(), repo_type="dataset", revision=revision)
    folders = {e.path for e in entries if isinstance(e, RepoFolder)}
    databases = [c["database"] for c in DATASET_DEFAULT_CONFIG.values()]
    return [d for d in dict.fromkeys(databases) if d in folders]


def missing_files(database, datasets_dir=None):
    """Files of a downloaded dataset that are missing (all, if its manifest is missing)."""
    dataset_dir = os.path.join(get_datasets_dir(datasets_dir), database)
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return [manifest_path]
    with open(manifest_path) as f:
        manifest = json.load(f)
    paths = [
        os.path.join(dataset_dir, table, name)
        for table, info in manifest["tables"].items()
        for name in info["files"]
    ]
    return [p for p in paths if not os.path.exists(p)]


def is_downloaded(name, datasets_dir=None):
    return not missing_files(resolve_database(name), datasets_dir)


def download(
    *names, datasets_dir=None, repo_id=None, revision=None, version=None, force=False, quiet=False
):
    """Downloads datasets (names of datasets or databases, or "all", the datasets of the
    repository) and returns their folders.

    `version`: the release of the datasets (the tag v<version> of the repository), pinned in
    their folders so that runs keep it; default: the latest, which replaces older and pinned
    copies. `revision` (a branch, tag or commit) bypasses versions.

    Datasets already downloaded are skipped, unless `force`. Interrupted downloads resume.
    `quiet` hides the messages of each dataset (the progress bar of the download remains)."""

    if len(names) == 1 and isinstance(names[0], (list, tuple)):
        names = tuple(names[0])
    if version is not None:
        if revision is not None:
            raise ValueError("Give a version or a revision, not both")
        check_release(version)
        revision = release_tag(version)
    repo_id = repo_id or hf_repo()
    if any(n.lower() == "all" for n in names):
        names = repo_databases(repo_id, revision)
    databases = list(dict.fromkeys(resolve_database(n) for n in names))
    datasets_dir = get_datasets_dir(datasets_dir)

    dirs = []
    for database in databases:
        dataset_dir = os.path.join(datasets_dir, database)
        dirs.append(dataset_dir)
        local = local_version(database, datasets_dir)
        wanted = dataset_version(database, version)
        # A copy of another version is replaced (only its files that differ are downloaded), and
        # with an explicit version, also a copy built with the preprocessing scripts
        if version is not None:
            other_version = local != wanted
        elif revision is None:
            other_version = local is not None and local != wanted
        else:
            other_version = False
        if not force and not other_version and not missing_files(database, datasets_dir):
            _pin(dataset_dir, version, revision)
            if not quiet:
                print(f"{database}: already downloaded in {dataset_dir}{_version_text(database, datasets_dir)}", flush=True)
            continue
        size = DATABASE_SIZES_GB.get(database)
        size = f" ({size:g} GB)" if size is not None else ""
        if not quiet:
            what = f"version {wanted}" if revision is None or version is not None else revision
            replaces = f", replaces version {local}" if other_version and local else ""
            print(f"{database}: downloading {what}{size}{replaces} from {repo_id} to {dataset_dir}", flush=True)
        os.makedirs(datasets_dir, exist_ok=True)
        _snapshot_download(database, datasets_dir, repo_id, revision, force)
        missing = missing_files(database, datasets_dir)
        if not os.path.exists(os.path.join(dataset_dir, "manifest.json")):
            raise RuntimeError(f"{database} is not in the repository {repo_id}")
        if missing:
            raise RuntimeError(
                f"{database}: {len(missing)} files are missing after the download from "
                f"{repo_id}, e.g. {missing[0]}"
            )
        _pin(dataset_dir, version, revision)
    return dirs


def _pin(dataset_dir, version, revision):
    """Pins a dataset downloaded with a version; a download of the latest one removes the pin
    (a download from another revision leaves it as is)."""
    path = os.path.join(dataset_dir, PIN_FILE)
    if version is not None:
        with open(path, "w") as f:
            f.write(f"{version}\n")
    elif revision is None and os.path.exists(path):
        os.remove(path)


def _version_text(database, datasets_dir):
    local = local_version(database, datasets_dir)
    if local is None:
        return ""
    pinned = pinned_release(database, datasets_dir)
    return f" (version {local}{f', pinned with --version {pinned}' if pinned else ''})"


def _snapshot_download(database, datasets_dir, repo_id, revision, force):
    """Downloads the files of `database`, several at a time. In a terminal, one progress bar
    shows the downloaded bytes of all the files (instead of one bar per file); in log files,
    there is no progress bar."""
    import threading

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import (
        are_progress_bars_disabled,
        disable_progress_bars,
        enable_progress_bars,
    )

    from pidsmaker.utils import console

    def run():
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{database}/*"],
            local_dir=datasets_dir,
            force_download=force,
        )

    sizes = None
    if console.INTERACTIVE:
        try:
            tree = HfApi().list_repo_tree(
                repo_id, path_in_repo=database, recursive=True, repo_type="dataset",
                revision=revision,
            )  # fmt: skip
            sizes = {f.path: f.size for f in tree if getattr(f, "size", None) is not None}
        except Exception:
            pass  # e.g. offline with a local mirror: the bars of huggingface_hub
        if not sizes:
            return run()

    was_disabled = are_progress_bars_disabled()
    disable_progress_bars()
    try:
        if sizes is None:
            return run()

        # The progress is read from the sizes of the files on disk: those downloaded, and those
        # being downloaded (`.incomplete` files in the download cache of `datasets_dir`)
        partial_dir = os.path.join(datasets_dir, ".cache", "huggingface", "download", database)

        def downloaded_bytes():
            done = 0
            for path, size in sizes.items():
                try:
                    done += min(size, os.path.getsize(os.path.join(datasets_dir, path)))
                except OSError:
                    pass
            for root, _, files in os.walk(partial_dir):
                for f in files:
                    if f.endswith(".incomplete"):
                        try:
                            done += os.path.getsize(os.path.join(root, f))
                        except OSError:
                            pass
            return done

        errors = []

        def target():
            try:
                run()
            except BaseException as e:  # Raised in the main thread
                errors.append(e)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        total = sum(sizes.values())
        with console.progress(
            None, desc="Downloading", total=total, unit="B", unit_scale=True, unit_divisor=1024
        ) as bar:
            while thread.is_alive():
                thread.join(0.5)
                bar.update(min(total, downloaded_bytes()) - bar.n)
            if not errors:
                bar.update(total - bar.n)
        if errors:
            raise errors[0]
    finally:
        if not was_disabled:
            enable_progress_bars()


def ensure_downloaded(cfg):
    """Downloads the dataset of `cfg` if it is missing, or updates it if it is older than the
    version runs use (`outdated`), unless $PIDSMAKER_AUTO_DOWNLOAD is 0 (then raises an error).
    Processes that download it at the same time wait for each other (file locks of
    huggingface_hub)."""
    from pidsmaker.utils.database import database_name

    database = database_name(cfg)
    datasets_dir = get_datasets_dir(getattr(cfg.database, "datasets_dir", None))
    missing = bool(missing_files(database, datasets_dir))
    old = not missing and outdated(database, datasets_dir)
    if not missing and not old:
        return
    pinned = pinned_release(database, datasets_dir)
    version = expected_version(database, datasets_dir)
    if os.environ.get("PIDSMAKER_AUTO_DOWNLOAD", "1") == "0":
        if missing:
            raise FileNotFoundError(
                f"Dataset {database} not found in {datasets_dir}: download it with "
                f"`pidsmaker download {cfg.dataset.name} --datasets_dir {datasets_dir}`"
            )
        local = local_version(database, datasets_dir)
        raise RuntimeError(
            f"Dataset {database} in {datasets_dir} is version {local}, and the latest is version "
            f"{version} ({RELEASES[version]}). Update it with `pidsmaker download "
            f"{cfg.dataset.name} --datasets_dir {datasets_dir}`, or keep version {local} with "
            f"`pidsmaker download {cfg.dataset.name} --version {local} --datasets_dir {datasets_dir}`"
        )
    from pidsmaker.utils import console

    size = DATABASE_SIZES_GB.get(database)
    size = f" ({size:g} GB)" if size is not None else ""
    if old:
        local = local_version(database, datasets_dir)
        console.log(
            console.style(
                f"{console.DOWN} Updating the dataset {database} from version {local} to {version}",
                "bold",
            )
            + console.style(
                f"  {RELEASES[version]}. Only its changed files are downloaded. To keep version "
                f"{local}: pidsmaker download {cfg.dataset.name} --version {local}",
                "dim",
            )
        )
    else:
        console.log(
            console.style(f"{console.DOWN} Downloading the dataset {database}{size}", "bold")
            + console.style(f"  from huggingface.co/datasets/{hf_repo()}", "dim")
        )
    start = time.time()
    download(database, datasets_dir=datasets_dir, version=pinned, quiet=True)
    console.log(
        console.style(f"{console.CHECK} Downloaded {database}", "green")
        + console.style(
            f"  version {local_version(database, datasets_dir) or 1}, in "
            f"{console.format_duration(time.time() - start)} to "
            f"{os.path.join(datasets_dir, database)}",
            "dim",
        )
    )


def list_datasets(datasets_dir=None):
    datasets_dir = get_datasets_dir(datasets_dir)
    print(f"Datasets in {datasets_dir} (Hugging Face repository: {hf_repo()})\n")
    print(f"{'Dataset':20s} {'Database':20s} {'Size (GB)':>10s}  {'Version':8s}  Downloaded")
    for dataset, config in DATASET_DEFAULT_CONFIG.items():
        database = config["database"]
        size = DATABASE_SIZES_GB.get(database)
        size = f"{size:g}" if size is not None else "?"
        done = ""
        if not missing_files(database, datasets_dir):
            done = "yes" + _version_text(database, datasets_dir)
            if outdated(database, datasets_dir):
                done += ", outdated: a run updates it"
        print(f"{dataset:20s} {database:20s} {size:>10s}  {dataset_version(database):<8d}  {done}")
    print("\nVersions of the datasets (pidsmaker download DATASET --version N):")
    for release, text in RELEASES.items():
        print(f"  {release}: {text}")


def cli(argv=None):
    parser = argparse.ArgumentParser(
        prog="pidsmaker download",
        description="Downloads datasets from Hugging Face. Interrupted downloads resume.",
    )
    parser.add_argument("datasets", nargs="*", help="Datasets (e.g. CADETS_E3 THEIA_E3), or `all`")
    parser.add_argument(
        "--list", action="store_true", help="Lists the datasets, their sizes and which are here"
    )
    parser.add_argument(
        "--datasets_dir",
        default=None,
        help="Where datasets are stored. Default: $PIDSMAKER_DATASETS_DIR, "
        f"else {DEFAULT_DATASETS_DIR}",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help=f"Hugging Face dataset repository. Default: $PIDSMAKER_HF_REPO, else {DEFAULT_HF_REPO}",
    )
    parser.add_argument(
        "--version",
        type=int,
        default=None,
        help="Version of the datasets (1: the first release; see --list), kept by runs. "
        f"Default: the latest ({LATEST_RELEASE})",
    )
    parser.add_argument(
        "--revision", default=None, help="Branch, tag or commit of the repository (advanced)"
    )
    parser.add_argument("--force", action="store_true", help="Downloads again, even if present")
    args = parser.parse_args(argv)

    if args.list:
        list_datasets(args.datasets_dir)
        return 0
    if not args.datasets:
        parser.print_help()
        return 1
    try:
        download(
            *args.datasets,
            datasets_dir=args.datasets_dir,
            repo_id=args.repo,
            revision=args.revision,
            version=args.version,
            force=args.force,
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    return 0
