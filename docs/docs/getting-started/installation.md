---
title: Installation
description: Install PIDSMaker with pip, and download the preprocessed provenance datasets (DARPA TC, OpTC, ATLASv2, CARBANAKv2) and network datasets (LANL, OpTC flows) from Hugging Face.
---

# Installation

PIDSMaker is a Python package: install it with pip, download a dataset, and run a system. Datasets are Parquet files read in place with [DuckDB](https://duckdb.org/), so there is no database server to set up.
{ .lead }

!!! info "Requirements"
    - :fontawesome-brands-linux: **Linux**, ideally with an :simple-nvidia: **NVIDIA GPU**, for all datasets. Without a GPU, PIDSMaker [falls back to CPU](quickstart.md#gpu-or-cpu).
    - :fontawesome-brands-apple: **macOS** (Apple Silicon), on CPU, for most datasets: 32 GB of RAM is ideal. See [macOS](#macos).
    - **Python 3.11 to 3.13**. We create the environment with [conda](https://docs.conda.io/en/latest/miniconda.html).
    - Disk space for the datasets you pick (0.16 to 74 GB each) and for the [artifacts of your runs](#paths).

    On an HPC cluster, see [HPC clusters](#hpc-clusters).

## 1. Install PIDSMaker

=== "From PyPI"

    ```shell
    conda create -n pids python=3.11
    conda activate pids
    pip install pidsmaker
    ```

=== "From source"

    To change the code or the configs of PIDSMaker, e.g. to [add a system](../guide/tutorial.md), install it from a clone of the repository, in editable mode: your changes are used without reinstalling.

    ```shell
    git clone https://github.com/ubc-provenance/PIDSMaker.git && cd PIDSMaker
    conda create -n pids python=3.11
    conda activate pids
    pip install -e .
    ```

This installs the `pidsmaker` command, with the configs of all systems and the ground truth of all datasets. Check it with `pidsmaker --help`.

!!! note "PyTorch with CUDA, or CPU only"
    PIDSMaker pins `torch==2.14.1`. On Linux, pip installs it from PyPI with CUDA 13.0, which needs an NVIDIA driver 580 or later (the driver version is shown by `nvidia-smi`). With an older driver, PyTorch does not see the GPU and PIDSMaker runs on CPU: install the build of PyTorch with CUDA 12.6 first, which runs with drivers 525 and later:

    ```shell
    pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    pip install pidsmaker
    ```

    On a machine without a GPU, you can install the much smaller CPU-only build of PyTorch first, the same way, with `--index-url https://download.pytorch.org/whl/cpu`.

??? tip "Optional: compiled extensions of PyTorch Geometric"
    PIDSMaker does not need the compiled extensions of PyTorch Geometric: without them, it falls back to pure PyTorch, with the same results. Since PyTorch 2.13, `torch_scatter` and `torch_sparse` are no longer built, and `pyg_lib` is the only one. It can be installed for your build of PyTorch, e.g. with CUDA 12.6:

    ```shell
    pip install pyg_lib -f https://data.pyg.org/whl/torch-2.14.0+cu126.html
    ```

Optional dependencies are installed as extras, e.g. `pip install "pidsmaker[viz]"`, or `pip install -e ".[viz,test]"` from source:

| Extra | Installs | For |
|---|---|---|
| `viz` | `umap-learn` | The UMAP projections of the [embedding visualizer](../features/visualization.md) |
| `test` | `pytest`, `pytest-xdist`... | The [tests](../community/contributing.md#before-opening-a-pull-request) |

<span id="1-download-the-datasets"></span>
<span id="download-the-dumps"></span>
<span id="4-load-the-databases"></span>

## 2. Download the datasets

We provide **preprocessed versions** of all the [datasets](../guide/datasets.md) as Parquet files in the Hugging Face repository [`pidsmaker/datasets`](https://huggingface.co/datasets/pidsmaker/datasets). PIDSMaker reads them in place with DuckDB: a dataset takes the same space on disk once used. Sizes go from 0.16 GB (`ATLASV2_EDR`) to 74 GB (`TRACE_E5`), 178 GB in total (see the [overview of the datasets](../guide/datasets.md#overview)).

!!! tip "New to PIDSMaker?"
    Start with `CADETS_E3`, `THEIA_E3` or `CLEARSCOPE_E3` for provenance-based detection, and `LANL` for network detection: they are small (0.4 to 1.3 GB) and the most used in papers.

Download datasets by name (case-insensitive):

```shell
pidsmaker download CADETS_E3 LANL   # some datasets
pidsmaker download all              # all datasets
pidsmaker download --list           # the datasets, their sizes, and which are downloaded
```

You can also skip this step: a run downloads its dataset the first time it needs it (set `PIDSMAKER_AUTO_DOWNLOAD=0` to get an error instead).

- Datasets are stored in `~/.cache/pidsmaker/datasets/`, one folder per dataset. To use a larger disk, set `PIDSMAKER_DATASETS_DIR`, e.g. in your `~/.bashrc` (or pass `--datasets_dir` to both `pidsmaker download` and your runs).
- Downloading again resumes interrupted downloads and skips complete datasets (`--force` downloads them again). All options are in the [command line reference](../reference/cli.md#downloading-datasets).
- PIDSMaker 4.x read its datasets from a Postgres server, with Docker: it stays available at the tag [`4.0.0`](https://github.com/ubc-provenance/PIDSMaker/releases/tag/4.0.0). To build the datasets yourself, see [Building datasets from scratch](from-scratch.md).

### Versions of the datasets

The datasets are versioned: version 2 (December 2026) fixes `CLEARSCOPE_E3`, `CLEARSCOPE_E5` and `TRACE_E3`. In version 1, the remote address and port of their netflows (`dst_addr` and `dst_port` of `netflow_node_table`) were the first two characters of the UUID of each netflow instead (e.g. `0` and `0` for every netflow of ClearScope), a bug of the scripts that built the databases they were exported from ([orthrus#24](https://github.com/ubc-provenance/orthrus/issues/24)). Version 2 reads them from the raw DARPA logs, and changes nothing else: same rows, same order, same events. The other datasets are the same in both versions. Systems that use the addresses of netflows in their features (most of them) give other results on these three datasets: the [leaderboard](../guide/leaderboard.md) has a version 2 for them.

`pidsmaker download` downloads the latest version. A copy of an older version is updated by the next run (only the changed files are downloaded), or stops the run with `PIDSMAKER_AUTO_DOWNLOAD=0`.

To keep using version 1, e.g. to reproduce published results, download it with `--version`:

```shell
pidsmaker download CLEARSCOPE_E3 --version 1   # the files of version 1, kept by runs
pidsmaker download CLEARSCOPE_E3               # back to the latest version
pidsmaker download --list                      # the version of each downloaded dataset
```

A dataset downloaded with `--version` is pinned: runs use it as it is. Graphs built from different versions of a dataset are kept apart in the artifacts, so you can switch between them. In the Hugging Face repository, each version is a tag (`v1`, `v2`): from Python, `huggingface_hub.snapshot_download("pidsmaker/datasets", repo_type="dataset", revision="v1", allow_patterns=["clearscope_e3/*"])`.

<span id="6-log-in-to-weights-biases"></span>

## 3. Log in to Weights & Biases

PIDSMaker uses [Weights & Biases](https://wandb.ai/site/) (W&B) to log, plot and keep the history of experiments. We **highly** recommend it, but it is optional.
Create an account, then log in with the API key from your W&B dashboard:

```shell
wandb login
```

Runs started with `--wandb` then send their logs, metrics and figures to W&B.

## Check your installation

Run a first system on a dataset (downloaded first if needed):

<div class="pm-families" markdown>

=== "Provenance"

    ```shell
    pidsmaker velox CADETS_E3
    ```

=== "Network"

    ```shell
    pidsmaker euler LANL
    ```

</div>

If the pipeline starts building the graphs, you are all set. Continue with the [Quickstart](quickstart.md).

??? question "Something went wrong?"
    See [FAQ & troubleshooting](../community/faq.md), or ask on [Discord](https://discord.gg/jecmkTABUg).

## Where files are stored { #paths }

| Files | Default | Change it with |
|---|---|---|
| Datasets | `~/.cache/pidsmaker/datasets/` | `--datasets_dir`, or `$PIDSMAKER_DATASETS_DIR` |
| Artifacts: everything a run produces (graphs, models, results...) | `/home/artifacts/` if this folder exists, else `artifacts/` in the folder where you run `pidsmaker` | `--artifact_dir`, or `$PIDSMAKER_ARTIFACT_DIR` |

Artifacts take much more space than datasets (a single run can produce 15 GB or more on E3 datasets): point them to a large disk. Set `PIDSMAKER_ARTIFACT_DIR` rather than relying on the working directory, so that all your runs share the [cache of their tasks](../guide/pipeline.md#caching-of-tasks). All the environment variables are listed in the [command line reference](../reference/cli.md#environment-variables).

## macOS

PyTorch 2.14.1 has wheels for Apple Silicon, so PIDSMaker installs [as above](#1-install-pidsmaker). It runs on CPU: PIDSMaker does not use the GPU of Macs.

- **Memory.** Runs on provenance datasets can take more than 15 GB of RAM, and the largest datasets (`TRACE_E3` and the E5 datasets) need more memory and disk than a laptop has. PIDSMaker prints a warning at the beginning of a run when less than 16 GB are available. Graph construction uses less memory with fewer processes, e.g. `--num_workers=2`.
- **Port 5000** is used by AirPlay Receiver. Start the [embedding visualizer](../features/visualization.md) on another port (`--port 5001`), or turn AirPlay Receiver off in **System Settings > General > AirDrop & Handoff**.

## HPC clusters { #hpc-clusters }

PIDSMaker needs nothing more on a cluster than on any Linux machine. On a login node, install it as [above](#1-install-pidsmaker) (load your cluster's conda module first if it has one). Home directories are often small: store the datasets and the artifacts on a large filesystem, e.g. your project or scratch space, in your `~/.bashrc` or job scripts:

```shell
export PIDSMAKER_DATASETS_DIR=/path/to/large/disk/pidsmaker/datasets
export PIDSMAKER_ARTIFACT_DIR=/path/to/large/disk/pidsmaker/artifacts
```

Compute nodes often have no internet access. From a login node, download the datasets, and import PIDSMaker once so that it downloads the NLTK tokenizer data:

```shell
pidsmaker download CADETS_E3 THEIA_E3
python -c "import pidsmaker.utils.utils"  # NLTK tokenizer data, in ~/.cache/pidsmaker/nltk_data
```

In your jobs, activate the environment, set `PIDSMAKER_AUTO_DOWNLOAD=0` (a missing dataset then stops the run with an error, instead of a download attempt), and run `pidsmaker SYSTEM DATASET`.
