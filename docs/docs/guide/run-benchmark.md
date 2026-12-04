---
title: Build a leaderboard
description: Benchmark PIDSMaker systems on your datasets with `pidsmaker benchmark`, a hyperparameter search per system and dataset, mean and std over seeds, a leaderboard, and the best models published to Hugging Face with their configs, scores and versions.
---

# Build a leaderboard

`pidsmaker benchmark` runs a set of systems on a set of datasets, tunes each of them with a small hyperparameter search, ranks them, and packages the best model of each pair with everything needed to reproduce or reuse it. The [Leaderboard](leaderboard.md) is built this way; this page shows how to build your own, or replay it.
{ .lead }

## Quick start

```shell
pidsmaker benchmark run example --out bench/          # Velox and MAGIC on CADETS_E3
pidsmaker benchmark status bench/                     # progress, from another terminal
pidsmaker benchmark leaderboard bench/                # ranking, tables and tuned configs
pidsmaker benchmark upload bench/ --repo <user>/<name> # the best models, to Hugging Face
```

`example` is a spec shipped in [`config/benchmark/`](https://github.com/ubc-provenance/PIDSMaker/tree/main/config/benchmark) (list them with `pidsmaker benchmark specs`). To benchmark your own selection, copy it and edit it, then pass its path instead of its name. Add `--dry-run` to see the jobs without running them.

## How it works

```mermaid
flowchart LR
    S(["Spec<br/>systems × datasets"]) --> J["Jobs<br/>one per system and dataset"]
    J --> C["Search<br/>configs of each job"]
    C --> B["Best config<br/>bundled in best/"]
    B --> L(["leaderboard"])
    B --> U(["upload<br/>Hugging Face"])
    C --> W(["wandb<br/>W&B runs"])

    classDef stage fill:#e5602a1f,stroke:#e5602a,stroke-width:1.5px;
    classDef io fill:#5f708022,stroke:#5f7080,stroke-width:1.5px;
    class J,C,B stage;
    class S,L,U,W io;
```

A benchmark is one **job** per system and dataset. A job runs the pipeline once per config of a **coordinate search** over the hyperparameters of the system, one key at a time. By default, it is the search of the [Leaderboard](leaderboard.md#methodology): `training.lr` at 1×, 0.1× and 10× the default of the system, then, at the best learning rate, `training.node_hid_dim` at 0.5× and 2×. That is five configs per job.

The configs of a job share their artifacts: the first config runs alone and builds the graphs and features, which the next ones reuse. Then the configs of a stage of the search, which do not depend on each other, run at the same time when `--parallel` leaves slots free. The **best config** has the highest `metric` (`adp_score` by default), ties broken by `tiebreak` (discrimination), then by the default config. Each config is evaluated at its best epoch, as in a normal run.

At the end of a job, the best config is **bundled** in `<out>/best/<dataset>/<system>/` (see [Outputs](#outputs)), and the artifacts of the job are pruned: the models and evaluation outputs are kept, and the graphs, features and losses, which can be recomputed, are deleted.

!!! warning "Scores are optimistic"
    The best config is selected on the test set, with the attack labels: the tuned scores are an upper bound of what the search achieves without labels. With a single seed per config, small differences fall within [seed-to-seed variation](../features/instability.md): run several seeds with [`--run_n_times`](#mean-and-std-over-seeds).

## The spec

A spec is a YAML file:

```yaml title="my_bench.yml"
name: my_bench
description: Velox against my variant on DARPA TC E3.

datasets: [CADETS_E3, THEIA_E3, CLEARSCOPE_E3]

search:                            # coordinate search, one stage per key, in this order
  training.lr: [1, 0.1, 10]        # factors of the default value of each system
  training.node_hid_dim: [0.5, 2]  # factors, at the best value of the previous keys
follow:                            # keys set to the value of another when equal to it by default
  training.node_out_dim: training.node_hid_dim
metric: adp_score                  # selects the best config of each search
tiebreak: discrimination
run_n_times: 1                     # > 1: each config runs N times, ranked by the mean
timeout_h: 12                      # kills a config running longer (optional)
costs: costs.json                  # estimated hours per job, to balance --shard (optional)
version: 1                         # version of the leaderboard (optional, see below)

systems:
  velox: {}                        # a system of PIDSMaker, with its config/velox.yml
  argus:
    args: [--batching.edge_features=edge_type]   # args of all its runs
  my_velox:                        # any id; `model` is the system it runs
    model: velox
    name: Velox (30 epochs)        # name on the leaderboard
    family: prov                   # prov or net, for the family filter of the page
    args: [--training.num_epochs=30]
    dataset_args:                  # args of one dataset
      THEIA_E3: [--training.num_epochs=20]
    datasets: [CADETS_E3]          # a subset of the datasets
    search:                        # a search of its own (or `none`: its default config only)
      training.lr: {values: [0.001, 0.0001]}     # absolute values instead of factors
```

| Key | Default | Description |
|---|---|---|
| `datasets` | required | Datasets of every system, in the order of the leaderboard. |
| `systems` | required | One entry per system, by id (a list of system names works too). |
| `search` | lr then width, as above | Searched keys, in order: a list of factors of the default value, or `{values: [...]}`. `none` runs the default config only. |
| `follow` | `node_out_dim` follows `node_hid_dim` | Keys that take the value of another key when both are equal by default. |
| `metric`, `tiebreak` | `adp_score`, `discrimination` | Metrics that select the best config: any metric of the evaluation, e.g. `auc`, `ap`, `mcc`, `precision`, `recall`. |
| `run_n_times` | 1 | Runs of each config, with different seeds (see below). |
| `timeout_h` | none | Time limit of one config, in hours. |
| `costs` | none | JSON file `{"<system>__<dataset>": hours}`, relative to the spec: `--shard` then gives each machine about the same hours instead of every n-th job (a job without a cost counts as the median). |
| `version` | none | Version of the leaderboard (1, 2, ...): its page data, Hugging Face folder and W&B tag are `v<version>`, so that each version stays available. See [Versions](#versions). |

Per system: `model`, `name`, `family`, `args`, `dataset_args`, `datasets` and `search`, as in the example. Args are the usual [command-line arguments](../reference/cli.md) of `pidsmaker <model> <dataset>`; `${VAR}` is replaced by the environment variable `VAR` (e.g. a machine-specific path), and a system whose variables are not set stops the run, unless it is left out with `--systems`.

## Running

```shell
pidsmaker benchmark run my_bench.yml --out bench/ --parallel 4 --gpus 0,1
```

| Option | Description |
|---|---|
| `--out DIR` | Folder of the benchmark. Running the same command again **resumes** it: finished configs are kept, and a job whose plan changed (args, search, metric, number of runs) runs again. |
| `--parallel N` | Configs at a time, one GPU process each (default 1). The configs of one stage of a search are independent, so they run at the same time when slots are free; up to N jobs are in progress. |
| `--gpus 0,1` | GPUs: job slot *i* uses GPU *i* mod #GPUs (default: all visible GPUs). |
| `--run_n_times N` | Runs each config N times with different seeds; configs are ranked by the mean of the metric. |
| `--tuned` | Runs the tuned config of each system (`--tuned`, from `config/tuned_baselines/`) instead of a search. |
| `--metric NAME` | Metric that selects the best configs (default: `metric` of the spec, `adp_score`). |
| `--systems a,b`, `--datasets x,y` | Only these systems and datasets of the spec. |
| `--shard i/n` | Only every n-th job from the i-th, to split the jobs over n machines. |
| `--timeout_h H`, `--threads T` | Time limit of a config; CPU threads per job (default: #CPUs / parallel). |
| `--keep_artifacts models\|all\|none` | What is kept of the artifacts of a finished job (default `models`: the models and evaluation outputs). The bundle of the best config is written in every case. |
| `--no_scores` | Does not bundle the scores of the best configs (they can be large on big datasets). |
| `--wandb_project ENTITY/PROJECT` | Logs each config as a run of this [W&B](#weights-biases) project (offline, uploaded with `pidsmaker benchmark wandb`). |
| `--wandb_online` | With `--wandb_project`, logs the runs online as they run. |
| `--dry-run` | Prints the jobs and exits. |

`Ctrl-C` stops the running configs; the same command resumes. `pidsmaker benchmark status bench/` shows each job: done (with its best config and score), running (config and time), stopped or pending.

Each config runs `pidsmaker <model> <dataset> <args>` in its own process, with `--keep_best_epoch_only`, `--save_weights` (the weights of the best epoch) and `--metrics_file` (its metrics as JSON), and the environment of reproducible runs (`PYTHONHASHSEED=0`, `CUBLAS_WORKSPACE_CONFIG`). Its exact command and log are in `bench/runs/<job>/<config>/`.

### Mean and std over seeds

With `--run_n_times N` (or `run_n_times: N` in the spec), each config runs N times with the [`run_n_times` experiment](../features/instability.md#measuring-instability): the features are computed once, and run *i* trains with the training seed of the config + *i*. The configs are ranked by `adp_score_mean`, and the leaderboard shows the mean ± std over the runs; the bundle has the weights and scores of every run.

A search with N runs costs N times more. To measure the stability of tuned configs only, run them without a search:

```shell
pidsmaker benchmark run leaderboard --out bench_seeds/ --tuned --run_n_times 5 --parallel 4
```

### On several machines

The runner only shares files: with `--shard i/n`, each machine runs its share of the jobs. With a shared folder (e.g. NFS), give all of them the same `--out`:

```shell
pidsmaker benchmark run leaderboard --out /shared/bench --shard 1/3 --parallel 4   # machine 1
pidsmaker benchmark run leaderboard --out /shared/bench --shard 2/3 --parallel 4   # machine 2
pidsmaker benchmark run leaderboard --out /shared/bench --shard 3/3 --parallel 4   # machine 3
```

Each machine runs its jobs in the order of the spec (systems, then datasets). By default, shard *i* takes every n-th job from the *i*-th, so it always gets the same datasets of each system; when the jobs take very different times, give the spec `costs` (e.g. the hours of a previous run) so that the machines finish together.

Without a shared folder, each machine writes its own folder; copy them to one machine (without the artifacts of the jobs) and merge them:

```shell
rsync -a --exclude artifacts machine2:bench/ bench_m2/
rsync -a --exclude artifacts machine3:bench/ bench_m3/
pidsmaker benchmark merge bench_all/ bench/ bench_m2/ bench_m3/
pidsmaker benchmark leaderboard bench_all/
pidsmaker benchmark upload bench_all/ --repo <user>/<name>
```

`merge` takes the jobs, configs, summaries and bundles of every folder (a job finished on several machines is taken from its last run), so it can be run again as the shards progress. Each machine needs PIDSMaker at the same commit and the datasets.

## Outputs

```
bench/
  spec.yml, jobs.json            the spec and the jobs
  runs/<job>/<config>/           cmd.txt, run.log, result.json (metrics), info.json
  runs/<job>/artifacts/          models and evaluation outputs of the job
  runs/<job>/summary.json        every config of the job, its metrics, the default and the best
  collected/<job>.json           copy of the summaries
  best/<dataset>/<system>/       the bundle of the best config
```

A bundle has:

- `weights/`: the weights of the best epoch (`state_dict.pkl`, and the models of the featurization such as `word2vec.model`), one folder per run with several runs;
- `config.yml`: the resolved config of the run; `command.txt`: the command that reproduces it;
- `metrics.json`: all the metrics of the best epoch (with several runs: their mean, std, min and max, and each run);
- `distribution.svg`: the distribution of the anomaly scores of the test set, benign vs each attack, with the threshold, as on the leaderboard page;
- `scores/edge_scores.parquet`: one row per test edge (`srcnode`, `dstnode`, `time`, `edge_type`, its score `loss`, its labels), and for node-level systems `scores/node_scores.parquet` (`node`, `score`, `y_true`, `y_pred`, `attack`: -1 if benign). Node ids are the `index_id` of the nodes of the dataset;
- `meta.json` and `README.md`: the system, dataset, config, score, seeds, best epochs, and the versions: PIDSMaker and its commit (`<sha>-dirty` when the code had uncommitted changes), Python, PyTorch, PyG, CUDA and the GPU.

## Leaderboard

```shell
pidsmaker benchmark leaderboard bench/ [--metric auc]
```

prints the ranking (mean over the datasets, then each dataset) and writes:

- `bench/leaderboard/` (`bench/leaderboard/v<version>/` with a [version](#versions)): `leaderboard.json` and `configs.json` (the data of the leaderboard page), `leaderboard.csv` (one row per system and dataset), and `figures/` (the score distributions);
- `bench/tuned_baselines/<dataset>/tuned_<system>.yml`: the best hyperparameters of each search, loaded with `--tuned` once copied to `config/tuned_baselines/` (or written there directly with `--config-dir config/tuned_baselines`).

`--metric` ranks the systems by another metric of their best config (default: the metric that selected the configs). On the page, the **Rank by** menu does the same.

To browse your results on the leaderboard page of the docs, write them into its assets and serve the docs (see `docs/README.md`):

```shell
pidsmaker benchmark leaderboard bench/ --out docs/docs/assets/leaderboard
cd docs && zensical serve
```

This replaces the data of the leaderboard of the docs in your clone; `git checkout docs/docs/assets/leaderboard` restores it.

### Versions

With a `version` in the spec, each output of the benchmark is kept per version: `leaderboard --out DIR` writes into `DIR/v<version>/` and lists the version in `DIR/versions.json` (the page shows the latest and has a menu for the others), `upload` writes into the folder `v<version>/` of the repository (whose README lists the versions), and `wandb` tags every run with `v<version>`. `--version N` sets another version on these three commands, e.g. to rebuild an earlier one. For a new version of a leaderboard, increase `version` in its spec and run the benchmark into a new folder.

## Weights & Biases

With `--wandb_project <entity>/<project>`, each config is a run of that project: its per-epoch losses and metrics, evaluation figures, config, and GPU, CPU and memory usage. Runs are named `<job>/<config>` (e.g. `velox__CADETS_E3/lr0.001_h64`), grouped by job, and tagged with the system, the dataset and the spec. They are logged **offline**, in the folder of each config, so that a network or W&B outage does not stop the benchmark; upload them at the end (or as it goes, it can be run again):

```shell
pidsmaker benchmark run leaderboard --out bench/ --wandb_project <entity>/<project>
pidsmaker benchmark wandb bench/            # uploads the runs, tags the best and default configs (and the version)
pidsmaker benchmark leaderboard bench/      # links each result to its run
```

Only the attempt that produced the result of each config is uploaded, not interrupted ones. The runs are uploaded without the paths, hostnames and user names of the machines that ran them, in their config, metadata, logs and files (`--keep_paths` uploads them as logged); `--project NAME --again` uploads them again into another project. The upload needs a W&B key: `wandb login`, `WANDB_API_KEY`, or a `WANDB_API_KEY=...` line in a `.env` file of the working directory or of PIDSMaker (also read for `HF_TOKEN`). To share the results read-only, make the project public in its settings on W&B (anyone can view it, only its members can edit it), and publish a [report](https://docs.wandb.ai/guides/reports/) of the panels to show.

## Publish the best models

```shell
hf auth login                                              # once, with a write token
pidsmaker benchmark upload bench/ --repo <user>/<name> --dry-run
pidsmaker benchmark upload bench/ --repo <user>/<name> [--private]
pidsmaker benchmark leaderboard bench/                     # links each result to its weights
```

The upload pushes `bench/best/` to a Hugging Face model repository, created if needed, in one commit: one folder per dataset and system (in `v<version>/` with a [version](#versions)), and a README that lists them. The text files are published without the paths of the machines: the folders of the artifacts, of PIDSMaker, of the datasets and of the SPIDER weights become `<artifact_dir>`, `<pidsmaker>`, `<datasets_dir>` and `<weights dir>`. The repository is recorded in `bench/hf.json`, and the leaderboard links each result to its folder.

To reuse a published bundle, download its folder:

```shell
hf download <user>/<name> --include "CADETS_E3/velox/*" --local-dir models/
```

Its scores can be analyzed without running anything:

```python
import pandas as pd

edges = pd.read_parquet("models/CADETS_E3/velox/scores/edge_scores.parquet")
nodes = pd.read_parquet("models/CADETS_E3/velox/scores/node_scores.parquet")
nodes.sort_values("score", ascending=False).head(20)   # the most anomalous nodes, with their attack
```

To evaluate it with its weights instead of training, follow [Evaluate the published weights](leaderboard.md#evaluate-the-published-weights): with a single run per config, the weights are directly in `weights/`, and `--from_weights` is added to the command of `command.txt`. `--from_weights` loads the weights of the detector (`state_dict.pkl`, or `submodels.pkl` for ThreaTrace) and the models of the featurization (`weights/featurization/`, e.g. word2vec, fasttext, doc2vec or graph2vec), so that the evaluation reproduces the bundled metrics.

## Replay the leaderboard

[`config/benchmark/leaderboard.yml`](https://github.com/ubc-provenance/PIDSMaker/blob/main/config/benchmark/leaderboard.yml) is the benchmark of the [Leaderboard](leaderboard.md): its 18 systems, 9 datasets, search and args. Velox + SPIDER needs the [SPIDER weights](../features/pretrained_encoders.md#pretrained-weights):

```shell
export PIDSMAKER_SPIDER_WEIGHTS=$PWD/weights/spider
pidsmaker benchmark run leaderboard --out bench_leaderboard/ --parallel 4
```

It is 162 jobs, each five configs trained five times: about 1,400 hours of jobs, run 4 at a time per A100, so about two weeks on one GPU or five days on three (the slowest are Jbeil, OCR-APT and Kairos on OpTC and CLEARSCOPE_E5). One system or dataset at a time works too (`--systems kairos --datasets THEIA_E3`), as does the tuned config of every system with several seeds (`--tuned --run_n_times 5`). The header of the spec gives the commands used to run it on three machines and publish it.

The leaderboard page and the tuned configs of the repository are generated from the results of its sweeps, kept in `scripts/leaderboard/results/` (the summary of every job, with the metrics of each config):

```shell
python scripts/leaderboard/sync_results.py --from /path/to/tuning  # after new sweeps: copies their results into the repo
python scripts/leaderboard/build_leaderboard.py                    # rebuilds the page data and config/tuned_baselines/
```
