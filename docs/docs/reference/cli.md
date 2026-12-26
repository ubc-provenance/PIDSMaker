---
title: Command line
description: The pidsmaker command, its flags, the download of datasets, the environment variables of PIDSMaker, and the helper scripts used to run experiments.
---

# Command line

The `pidsmaker` command is the single entry point of the framework: it runs a system on a dataset, [downloads datasets](#downloading-datasets), and [runs benchmarks](../guide/run-benchmark.md) (`pidsmaker benchmark run|status|leaderboard|merge|wandb|upload|specs`). Besides the [task arguments](tasks.md), a run accepts the flags below, which control how it is executed rather than what it computes.
{ .lead }

```shell
pidsmaker SYSTEM DATASET [FLAGS] [--task.argument=value ...]
```

From a clone of the repository, `python pidsmaker/main.py SYSTEM DATASET ...` is equivalent, without the environment of [reproducible runs](#reproducibility).

| Positional | Description |
|---|---|
| `SYSTEM` | Name of a YAML config in `config/`, without the extension (e.g. `velox`, `pretrained_velox`, `euler`). See [Systems](../guide/systems.md). |
| `DATASET` | Name of a dataset in `DATASET_DEFAULT_CONFIG` (e.g. `CADETS_E3`, `optc_h201`, `LANL`, `OPTC_NET`). See [Datasets](../guide/datasets.md). |

Any argument from the [Reference](tasks.md) can be passed as `--task.argument=value`; it overrides the YAML config.

## Pipeline control

| Flag | Default | Description |
|---|---|---|
| `--force_restart TASK` | | Re-runs the pipeline from `TASK` (e.g. `featurization`), overwriting the cached outputs. See [Forcing a restart](../guide/pipeline.md#forcing-a-restart). |
| `--restart_from_scratch` | off | Runs every task in a new folder with a random hash. Its outputs are deleted at the end of the run. |
| `--background` | off | Runs detached from the terminal, with a log file (see [below](#running-in-the-background)). |
| `--cpu` | off | Runs on CPU even if a GPU is available. |
| `--from_weights` | off | Loads the weights of the detector and of the featurization from `weights/<system>/<dataset>/` in PIDSMaker (a clone installed from source) instead of training them, then evaluates them. See [Evaluate the published weights](../guide/leaderboard.md#evaluate-the-published-weights). |
| `--save_for_viz` | off | Keeps the per-epoch checkpoints and test graphs needed by the [embedding visualizer](../features/visualization.md). |
| `--save_graph_preprocessing` | off | Saves the preprocessed graphs on disk (heavy). |

## Performance and outputs

These flags don't change the results, nor the task hashes. See [Performance](../guide/pipeline.md#performance) and [Disk usage](../guide/pipeline.md#disk-usage).

| Flag | Default | Description |
|---|---|---|
| `--num_workers N` | `min(8, #CPUs)` | Number of processes for CPU-bound preprocessing such as graph construction. |
| `--no_shared_node_features` | off | Stores node features per batch instead of in a shared table rebuilt for each batch. Uses much more memory; for debugging. |
| `--keep_best_epoch_only` | off | At the end of the pipeline, deletes the loss files, evaluation pickles and weights of all epochs except the best one (stats and plots are kept). Re-running evaluation afterwards only considers the kept epoch. |
| `--save_weights` | off | Saves the model weights of each epoch in `trained_models/model_epoch_<n>/` (with `--keep_best_epoch_only`, only those of the best epoch are kept), e.g. to publish them or reuse them with `--from_weights`. |
| `--metrics_file PATH` | none | Writes the final metrics of the run to a JSON file: those of the best epoch, or with `--experiment=run_n_times` their mean, std, min and max over the runs and the metrics of each run, with the paths of the outputs of each run. Used by [`pidsmaker benchmark`](../guide/run-benchmark.md). |

## Experiment tracking

| Flag | Default | Description |
|---|---|---|
| `--wandb` | off | Sends logs, metrics and figures to Weights & Biases. |
| `--project NAME` | `PIDSMaker` | W&B project of the run. |
| `--exp NAME` | | Name of the experiment, to group and find runs in W&B. |
| `--tags TAGS` | | W&B tags of the run. |

## Experiments and tuning

| Flag | Default | Description |
|---|---|---|
| `--experiment NAME` | `none` | Runs an experiment defined in `config/experiments/uncertainty/`, e.g. `run_n_times` to [measure instability](../features/instability.md). |
| `--tuning_mode MODE` | `none` | `hyperparameters` starts a W&B sweep. See [Hyperparameter tuning](../features/tuning.md). |
| `--tuning_file_path PATH` | | Sweep config to use instead of the dataset-specific one, relative to `config/experiments/tuning/` (e.g. `systems/default/tuning_my_system`). |
| `--sweep_id ID` | | Joins an existing W&B sweep, to run it with several agents. |
| `--tuned` | off | Loads the tuned hyperparameters of the system from `config/tuned_baselines/<dataset>/tuned_<system>.yml` (e.g. LARES and Argus on `OPTC_NET`). |

## Datasets and storage

| Flag | Default | Description |
|---|---|---|
| `--datasets_dir PATH` | `$PIDSMAKER_DATASETS_DIR`, else `~/.cache/pidsmaker/datasets` | Folder of the Parquet datasets, one subfolder per dataset. |
| `--artifact_dir PATH` | `$PIDSMAKER_ARTIFACT_DIR`, else `/home/artifacts/` if it exists, else `./artifacts/` | Folder where all task outputs are written. |

## Downloading datasets

`pidsmaker download` downloads datasets from Hugging Face (see [Download the datasets](../getting-started/installation.md#2-download-the-datasets)):

```shell
pidsmaker download DATASET [DATASET ...]   # or `all`
pidsmaker download --list                  # the datasets, their sizes, and which are downloaded
```

Dataset names are case-insensitive, and the names of their databases work too (e.g. `optc_051` for `optc_h051`). Datasets already downloaded are skipped (a copy of another version is replaced), and interrupted downloads resume where they stopped.

| Flag | Default | Description |
|---|---|---|
| `--list` | | Lists the datasets, their sizes, and which are downloaded. |
| `--datasets_dir PATH` | `$PIDSMAKER_DATASETS_DIR`, else `~/.cache/pidsmaker/datasets` | Where datasets are stored. |
| `--repo REPO` | `$PIDSMAKER_HF_REPO`, else `pidsmaker/datasets` | Hugging Face dataset repository. |
| `--version N` | the latest | Version of the datasets: `1` for the files of the first release (see [Versions of the datasets](../getting-started/installation.md#versions-of-the-datasets)). The dataset is pinned: runs use it as it is, until a download without `--version`. |
| `--revision REVISION` | | Branch, tag or commit of the repository (advanced; bypasses versions). |
| `--force` | off | Downloads the datasets again, even if they are already downloaded. |

The same from Python: `from pidsmaker.datasets import download; download("CADETS_E3")`.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `PIDSMAKER_DATASETS_DIR` | `~/.cache/pidsmaker/datasets` | Folder of the datasets (default of `--datasets_dir`). |
| `PIDSMAKER_ARTIFACT_DIR` | `/home/artifacts/` if it exists, else `./artifacts/` | Folder of the artifacts (default of `--artifact_dir`). |
| `PIDSMAKER_AUTO_DOWNLOAD` | `1` | A run downloads its dataset if it is missing, and updates it if it is an older version that is not pinned. With `0`, it stops with an error instead. |
| `PIDSMAKER_HF_REPO` | `pidsmaker/datasets` | Hugging Face dataset repository of the datasets (default of `--repo`). |
| `PIDSMAKER_DUCKDB_THREADS` | `8` | Threads of each DuckDB connection. Graph construction opens several connections at the same time, one per day. |
| `OMP_NUM_THREADS` | | CPU threads of PyTorch (by default, one per core). |

## Running in the background

`--background` runs the pipeline detached from the terminal: the run continues after you close it or log out, and its output goes to a log file in the current folder, `pidsmaker_SYSTEM_DATASET_<time>.log`, whose path the command prints. Several runs can be started in parallel this way.

```shell
pidsmaker orthrus CADETS_E3 --wandb --background
```

To run a system on several datasets one after the other, in the background:

```shell
nohup sh -c 'for d in CLEARSCOPE_E3 CADETS_E3 THEIA_E3; do pidsmaker SYSTEM $d --wandb --restart_from_scratch; done' > runs.log 2>&1 &
```

## Reproducibility

`pidsmaker` runs the pipeline with `PYTHONHASHSEED=0`, so that sets of strings are iterated in the same order in every run, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, needed by the deterministic algorithms of CUDA (`training.deterministic`). Values you set yourself are kept. `python pidsmaker/main.py` runs without them.
