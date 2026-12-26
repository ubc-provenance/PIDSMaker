"""Downloads of datasets (pidsmaker/datasets.py), from a fake Hugging Face repository, and the
`pidsmaker` command."""

import fnmatch
import json
import os
import shutil

import pytest

import pidsmaker.datasets as datasets
from pidsmaker.cli import main as cli_main
from pidsmaker.config.pipeline import ROOT_PROJECT_PATH

pytestmark = pytest.mark.no_database


def write_fake_dataset(dataset_dir):
    """A dataset with a manifest and two tables."""
    files = {
        "event_table": ["part-2018-04-10.parquet", "part-2018-04-11.parquet"],
        "file_node_table": ["part-00000.parquet"],
    }
    for table, names in files.items():
        os.makedirs(os.path.join(dataset_dir, table))
        for name in names:
            with open(os.path.join(dataset_dir, table, name), "w") as f:
                f.write(name)
    manifest = {"tables": {t: {"files": names} for t, names in files.items()}}
    with open(os.path.join(dataset_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A local repository with cadets_e3 and optc_051, served by a fake `snapshot_download`
    (same arguments and layout as huggingface_hub). Records its calls."""
    repo = tmp_path / "repo"
    for database in ["cadets_e3", "optc_051"]:
        write_fake_dataset(str(repo / database))
    calls = []

    def snapshot_download(repo_id, repo_type, revision, allow_patterns, local_dir, force_download):
        assert repo_type == "dataset"
        calls.append({"repo_id": repo_id, "revision": revision, "patterns": allow_patterns})
        for root, _, files in os.walk(repo):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), repo)
                if any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                    os.makedirs(os.path.join(local_dir, os.path.dirname(rel)), exist_ok=True)
                    shutil.copy(os.path.join(root, f), os.path.join(local_dir, rel))
        return local_dir

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        datasets, "repo_databases", lambda repo_id, revision: sorted(os.listdir(repo))
    )
    monkeypatch.delenv("PIDSMAKER_HF_REPO", raising=False)
    monkeypatch.delenv("PIDSMAKER_AUTO_DOWNLOAD", raising=False)
    return {"repo": repo, "calls": calls, "dir": str(tmp_path / "datasets")}


def test_resolve_database():
    assert datasets.resolve_database("CADETS_E3") == "cadets_e3"
    assert datasets.resolve_database("cadets_e3") == "cadets_e3"
    assert datasets.resolve_database("optc_h051") == "optc_051"
    assert datasets.resolve_database("OPTC_051") == "optc_051"
    with pytest.raises(ValueError, match="Unknown dataset"):
        datasets.resolve_database("cadets_e4")


def test_every_database_has_a_size():
    # Except the sample of the tests, which replaces the database of CLEARSCOPE_E3 (conftest.py)
    databases = {
        c["database"]
        for c in datasets.DATASET_DEFAULT_CONFIG.values()
        if c["database"] != "clearscope_e3_sample"
    }
    assert databases <= set(datasets.DATABASE_SIZES_GB)
    assert len(datasets.DATABASE_SIZES_GB) == len(datasets.DATASET_DEFAULT_CONFIG)


def test_download(fake_hub):
    dirs = datasets.download("CADETS_E3", "cadets_e3", "optc_h051", datasets_dir=fake_hub["dir"])
    # Each database once, into <datasets_dir>/<database>, only its own files
    assert dirs == [os.path.join(fake_hub["dir"], d) for d in ["cadets_e3", "optc_051"]]
    assert [c["patterns"] for c in fake_hub["calls"]] == [["cadets_e3/*"], ["optc_051/*"]]
    assert fake_hub["calls"][0]["repo_id"] == datasets.DEFAULT_HF_REPO
    assert sorted(os.listdir(fake_hub["dir"])) == ["cadets_e3", "optc_051"]
    assert datasets.is_downloaded("CADETS_E3", fake_hub["dir"])

    # Downloaded datasets are skipped, unless forced
    datasets.download("CADETS_E3", datasets_dir=fake_hub["dir"])
    assert len(fake_hub["calls"]) == 2
    datasets.download("CADETS_E3", datasets_dir=fake_hub["dir"], force=True)
    assert len(fake_hub["calls"]) == 3

    # A missing file (e.g. interrupted download) downloads the dataset again
    os.remove(os.path.join(fake_hub["dir"], "cadets_e3", "event_table", "part-2018-04-11.parquet"))
    assert not datasets.is_downloaded("CADETS_E3", fake_hub["dir"])
    datasets.download("CADETS_E3", datasets_dir=fake_hub["dir"])
    assert len(fake_hub["calls"]) == 4
    assert datasets.is_downloaded("CADETS_E3", fake_hub["dir"])


def test_download_all(fake_hub):
    """`all` downloads the datasets of the repository."""
    datasets.download("all", datasets_dir=fake_hub["dir"])
    assert [c["patterns"] for c in fake_hub["calls"]] == [["cadets_e3/*"], ["optc_051/*"]]


def test_download_dataset_not_in_repository(fake_hub):
    with pytest.raises(RuntimeError, match="theia_e3 is not in the repository"):
        datasets.download("THEIA_E3", datasets_dir=fake_hub["dir"])


def test_download_repo_from_env(fake_hub, monkeypatch):
    monkeypatch.setenv("PIDSMAKER_HF_REPO", "someone/mirror")
    datasets.download("CADETS_E3", datasets_dir=fake_hub["dir"], revision="v1")
    assert fake_hub["calls"][0]["repo_id"] == "someone/mirror"
    assert fake_hub["calls"][0]["revision"] == "v1"


def test_download_incomplete_repository(fake_hub):
    os.remove(fake_hub["repo"] / "cadets_e3" / "file_node_table" / "part-00000.parquet")
    with pytest.raises(RuntimeError, match="1 files are missing"):
        datasets.download("CADETS_E3", datasets_dir=fake_hub["dir"])


def make_cfg(datasets_dir):
    from pidsmaker.config import get_runtime_required_args, get_yml_cfg

    args, _ = get_runtime_required_args(
        return_unknown_args=True,
        args=[
            "orthrus",
            "CADETS_E3",
            "--datasets_dir",
            datasets_dir,
        ],
    )
    return get_yml_cfg(args)


def test_connection_downloads_missing_dataset(fake_hub, monkeypatch):
    from pidsmaker.utils.database import init_database_connection

    cfg = make_cfg(fake_hub["dir"])
    monkeypatch.setenv("PIDSMAKER_AUTO_DOWNLOAD", "0")
    with pytest.raises(FileNotFoundError, match="pidsmaker download CADETS_E3"):
        init_database_connection(cfg)
    assert fake_hub["calls"] == []

    monkeypatch.setenv("PIDSMAKER_AUTO_DOWNLOAD", "1")
    datasets.ensure_downloaded(cfg)
    assert len(fake_hub["calls"]) == 1
    assert datasets.is_downloaded("CADETS_E3", fake_hub["dir"])
    datasets.ensure_downloaded(cfg)
    assert len(fake_hub["calls"]) == 1


def test_cli(fake_hub, capsys):
    assert cli_main([]) == 0
    assert "pidsmaker download" in capsys.readouterr().out
    assert cli_main(["download", "--list", "--datasets_dir", fake_hub["dir"]]) == 0
    assert "CADETS_E3" in capsys.readouterr().out
    assert cli_main(["download", "cadets_e4", "--datasets_dir", fake_hub["dir"]]) == 1
    assert cli_main(["download", "CADETS_E3", "--datasets_dir", fake_hub["dir"]]) == 0
    assert datasets.is_downloaded("CADETS_E3", fake_hub["dir"])


def test_resources_found():
    """config/ and ground_truth/ are found, from the repository or the installed wheel."""
    assert os.path.isfile(os.path.join(ROOT_PROJECT_PATH, "config", "orthrus.yml"))
    assert os.path.isdir(os.path.join(ROOT_PROJECT_PATH, "ground_truth", "orthrus", "E3-CADETS"))


# --------------------------------------------------------------------------------------------
# Versions


def write_versioned_dataset(dataset_dir, version):
    """clearscope_e3 as in release 1 (manifest without version, exported from postgres) or 2."""
    os.makedirs(os.path.join(dataset_dir, "netflow_node_table"))
    os.makedirs(os.path.join(dataset_dir, "event_table"))
    with open(os.path.join(dataset_dir, "netflow_node_table", "part-00000.parquet"), "w") as f:
        f.write(f"netflows v{version}")
    with open(os.path.join(dataset_dir, "event_table", "part-00000.parquet"), "w") as f:
        f.write("events")
    manifest = {
        "source": "postgres",
        "tables": {t: {"files": ["part-00000.parquet"]} for t in ["netflow_node_table", "event_table"]},
    }
    if version > 1:
        manifest["version"] = version
    with open(os.path.join(dataset_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


@pytest.fixture
def versioned_hub(tmp_path, monkeypatch):
    """A repository whose tag v1 has clearscope_e3 in version 1, and whose main (and tag v2) has
    it in version 2 (cadets_e3 is the same in both)."""
    repos = {}
    for rev, version in [("v1", 1), ("v2", 2), (None, 2)]:
        repo = tmp_path / f"repo_{rev}"
        write_versioned_dataset(str(repo / "clearscope_e3"), version)
        write_fake_dataset(str(repo / "cadets_e3"))
        repos[rev] = repo
    calls = []

    def snapshot_download(repo_id, repo_type, revision, allow_patterns, local_dir, force_download):
        calls.append({"revision": revision, "patterns": allow_patterns})
        repo = repos[revision]
        for root, _, files in os.walk(repo):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), repo)
                if any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                    os.makedirs(os.path.join(local_dir, os.path.dirname(rel)), exist_ok=True)
                    shutil.copy(os.path.join(root, f), os.path.join(local_dir, rel))
        return local_dir

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.delenv("PIDSMAKER_HF_REPO", raising=False)
    monkeypatch.delenv("PIDSMAKER_AUTO_DOWNLOAD", raising=False)
    # The database of CLEARSCOPE_E3, which the tests replace with the sample (conftest.py)
    config = datasets.DATASET_DEFAULT_CONFIG["CLEARSCOPE_E3"]
    monkeypatch.setitem(config, "database", "clearscope_e3")
    monkeypatch.setitem(config, "database_all_file", "clearscope_e3")
    return {"calls": calls, "dir": str(tmp_path / "datasets")}


def netflows(datasets_dir):
    with open(os.path.join(datasets_dir, "clearscope_e3", "netflow_node_table", "part-00000.parquet")) as f:
        return f.read()


def test_dataset_versions():
    assert datasets.LATEST_RELEASE == max(datasets.RELEASES)
    assert datasets.dataset_version("clearscope_e3") == 2
    assert datasets.dataset_version("clearscope_e3", 1) == 1
    assert datasets.dataset_version("trace_e3") == datasets.dataset_version("clearscope_e5") == 2
    assert datasets.dataset_version("cadets_e3") == datasets.dataset_version("cadets_e3", 1) == 1
    for database, releases in datasets.CHANGED_IN.items():
        assert database in datasets.DATABASE_SIZES_GB
        assert set(releases) <= set(datasets.RELEASES)


def test_download_version(versioned_hub):
    d = versioned_hub["dir"]
    datasets.download("CLEARSCOPE_E3", datasets_dir=d)
    assert versioned_hub["calls"][-1]["revision"] is None
    assert datasets.local_version("clearscope_e3", d) == 2 and netflows(d) == "netflows v2"
    assert datasets.pinned_release("clearscope_e3", d) is None

    # An older version: the tag of its release, pinned
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1)
    assert versioned_hub["calls"][-1]["revision"] == "v1"
    assert datasets.local_version("clearscope_e3", d) == 1 and netflows(d) == "netflows v1"
    assert datasets.pinned_release("clearscope_e3", d) == 1
    assert not datasets.outdated("clearscope_e3", d)
    n = len(versioned_hub["calls"])
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1)  # already there
    assert len(versioned_hub["calls"]) == n

    # The latest version replaces it, and removes the pin
    datasets.download("CLEARSCOPE_E3", datasets_dir=d)
    assert netflows(d) == "netflows v2" and datasets.pinned_release("clearscope_e3", d) is None

    # Datasets that did not change: version 1 in every release
    datasets.download("CADETS_E3", datasets_dir=d, version=2)
    assert versioned_hub["calls"][-1]["revision"] == "v2"
    assert not datasets.outdated("cadets_e3", d)

    with pytest.raises(ValueError, match="No version 7"):
        datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=7)
    with pytest.raises(ValueError, match="not both"):
        datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1, revision="main")


def test_local_version_of_built_datasets(tmp_path):
    """A dataset built with the preprocessing scripts has no version: never outdated."""
    d = tmp_path / "clearscope_e3"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"source": "build_dataset_e3.py", "tables": {}}))
    assert datasets.local_version("clearscope_e3", str(tmp_path)) is None
    assert not datasets.outdated("clearscope_e3", str(tmp_path))
    (d / "manifest.json").write_text(json.dumps({"source": "postgres", "tables": {}}))
    assert datasets.local_version("clearscope_e3", str(tmp_path)) == 1
    assert datasets.outdated("clearscope_e3", str(tmp_path))


def make_clearscope_cfg(datasets_dir, monkeypatch):
    """A config of CLEARSCOPE_E3 on its full dataset (the tests replace it with the sample)."""
    cfg = make_cfg(datasets_dir)
    cfg.dataset.name = "CLEARSCOPE_E3"
    cfg.dataset.database = "clearscope_e3"
    cfg.construction.use_all_files = False
    return cfg


def test_runs_update_outdated_datasets(versioned_hub, monkeypatch):
    d = versioned_hub["dir"]
    cfg = make_clearscope_cfg(d, monkeypatch)
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, revision="v1")  # e.g. before versions
    assert datasets.outdated("clearscope_e3", d)

    monkeypatch.setenv("PIDSMAKER_AUTO_DOWNLOAD", "0")
    with pytest.raises(RuntimeError, match="--version 1"):
        datasets.ensure_downloaded(cfg)
    assert netflows(d) == "netflows v1"

    monkeypatch.setenv("PIDSMAKER_AUTO_DOWNLOAD", "1")
    datasets.ensure_downloaded(cfg)
    assert netflows(d) == "netflows v2" and not datasets.outdated("clearscope_e3", d)
    assert versioned_hub["calls"][-1]["revision"] is None

    # A pinned version is kept
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1)
    n = len(versioned_hub["calls"])
    datasets.ensure_downloaded(cfg)
    assert len(versioned_hub["calls"]) == n and netflows(d) == "netflows v1"


def test_dataset_version_in_graph_hash(versioned_hub, monkeypatch, tmp_path):
    """Graphs built from version 2 of a dataset have other paths than from version 1; datasets
    in version 1 keep their paths."""
    from pidsmaker.config.pipeline import set_task_paths

    def graphs_path(cfg):
        cfg._artifact_dir = str(tmp_path / "artifacts")
        set_task_paths(cfg)
        return cfg.construction._task_path

    d = versioned_hub["dir"]
    cfg = make_clearscope_cfg(d, monkeypatch)
    assert datasets.run_dataset_version(cfg) == 2
    latest = graphs_path(cfg)
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1)
    assert datasets.run_dataset_version(cfg) == 1
    assert graphs_path(cfg) != latest

    cfg = make_cfg(d)  # CADETS_E3: version 1 in every release
    before = graphs_path(cfg)
    monkeypatch.setattr(datasets, "CHANGED_IN", {})
    assert graphs_path(cfg) == before


def test_cli_version(versioned_hub, capsys):
    d = versioned_hub["dir"]
    assert cli_main(["download", "CLEARSCOPE_E3", "--version", "1", "--datasets_dir", d]) == 0
    assert netflows(d) == "netflows v1"
    assert cli_main(["download", "--list", "--datasets_dir", d]) == 0
    out = capsys.readouterr().out
    assert "pinned with --version 1" in out and "Versions of the datasets" in out
    assert cli_main(["download", "CLEARSCOPE_E3", "--version", "9", "--datasets_dir", d]) == 1


def test_download_version_replaces_built_dataset(versioned_hub):
    """A dataset built with the scripts is kept by downloads of the latest version, and replaced
    by a download of an explicit version."""
    d = versioned_hub["dir"]
    write_versioned_dataset(os.path.join(d, "clearscope_e3"), 2)
    manifest_path = os.path.join(d, "clearscope_e3", "manifest.json")
    manifest = json.load(open(manifest_path))
    manifest.pop("version")
    manifest["source"] = "build_dataset_e3.py"
    json.dump(manifest, open(manifest_path, "w"))
    datasets.download("CLEARSCOPE_E3", datasets_dir=d)
    assert versioned_hub["calls"] == []
    datasets.download("CLEARSCOPE_E3", datasets_dir=d, version=1)
    assert versioned_hub["calls"][-1]["revision"] == "v1" and netflows(d) == "netflows v1"
