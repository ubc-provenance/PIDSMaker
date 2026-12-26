---
title: Leaderboard
description: The systems of PIDSMaker ranked by their attack detection precision (ADP) on nine DARPA TC, OpTC and ATLASv2 datasets, overall and per dataset, after tuning their learning rate and embedding size (emb), with the tuned hyperparameters, configs and commands of every run.
---

# Leaderboard

The systems of PIDSMaker, tuned on nine datasets and ranked by [ADP](evaluation.md#metrics), overall and on each dataset. Open a system for its hyperparameters, metrics, config and the command that reproduces it; the [methodology](#methodology) is below.
{ .lead }

<div class="pm-ladder" markdown="0">
  <div class="pm-lb-skeleton" aria-label="Loading the leaderboard"><span></span><span></span><span></span></div>
  <noscript>The leaderboard needs JavaScript.</noscript>
</div>

This is version 2 of the leaderboard (v2): CLEARSCOPE_E3 and CLEARSCOPE_E5 were run again on version 2 of these datasets, whose netflows have their real remote address and port (see [Versions](#versions)). All its values are also in [`leaderboard.csv`](../assets/leaderboard/v2/leaderboard.csv), one row per system and dataset.

## Methodology

**Datasets.** CADETS_E3, THEIA_E3, CLEARSCOPE_E3, CLEARSCOPE_E5 and THEIA_E5 ([DARPA TC](datasets.md#darpa-tc)), optc_h051, optc_h201 and optc_h501 ([DARPA OpTC](datasets.md#darpa-optc)), and ATLASV2_EDR ([ATLASv2](datasets.md#atlasv2)). In v2, CLEARSCOPE_E3 and CLEARSCOPE_E5 are [version 2 of these datasets](../getting-started/installation.md#versions-of-the-datasets).

**Search.** Each system starts from its default config, the hyperparameters of its paper, and is tuned on each dataset with a coordinate search of five configs:

```mermaid
flowchart LR
    D(["Default config"]) --> S1
    subgraph S1 ["1 · Learning rate"]
        direction TB
        L1["lr × 1"] ~~~ L2["lr × 0.1"] ~~~ L3["lr × 10"]
    end
    S1 -- "best lr" --> S2
    subgraph S2 ["2 · emb, at the best lr"]
        direction TB
        W1["emb × 0.5"] ~~~ W2["emb × 2"]
    end
    S2 --> B(["Best config<br/>highest mean adp_score"])

    classDef stage fill:#e5602a1f,stroke:#e5602a,stroke-width:1.5px;
    classDef io fill:#5f708022,stroke:#5f7080,stroke-width:1.5px;
    class L1,L2,L3,W1,W2 stage;
    class D,B io;
```

The learning rate is `training.lr` and the embedding size (emb) `training.node_hid_dim` (`training.node_out_dim` follows it when both are equal by default). The best config is the best of the five. Each config is trained five times, with the training seeds 0 to 4 (the graphs and features are built once): its score is the mean `adp_score` of the five runs, shown with their standard deviation. Ties go to the higher mean discrimination, then to the default config.

**Ranking.** The *All datasets* tab ranks the systems by their `adp_score` averaged over the nine datasets.

The other tabs rank the systems on one dataset, by the mean `adp_score` of their best config, ties broken by the mean discrimination. The *Default config* view ranks the default configs the same way.

!!! warning "Scores are optimistic"
    The best config is selected on the test set: the attack labels that compute `adp_score` also pick the config. The tuned scores are therefore an upper bound of what tuning achieves without attack labels. Averaging five seeds makes the selection less sensitive to a lucky seed, but the standard deviations show that many systems remain [unstable](../features/instability.md): differences within a standard deviation are not significant. The scores of the default configs involve no selection on test labels.

**Systems.**

- The network systems Argus, LARES, E-GraphSAGE and Anomal-E run on these provenance datasets with `--batching.edge_features=edge_type` (see [Running across families](systems.md#running-across-families)). This argument is in their tuned configs.
- LARES is evaluated per edge (`edge_evaluation`, `best_adp`), not with the two-stage evaluation of its paper, which produces no `adp_score`.
- ProGrapher is evaluated per node (`--evaluation.used_method=node_evaluation`), not per time window as in its paper, which produces no `adp_score`: a node is scored by its key-indicator score in its snapshots. This argument is in its tuned configs.
- Jbeil on CLEARSCOPE_E5 was tuned on its learning rate only, in v1 and v2: each of its configs takes about 18 hours, and its search was stopped at the emb stage. The three learning rates have an `adp_score` of 0 in both versions (in v1, so did the two emb configs in the runs they had finished).
- **Velox + SPIDER** is Velox with node features from the frozen pretrained [SPIDER](../features/pretrained_encoders.md#spider) encoder (`pretrained_velox`), searched from the hyperparameters of the SPIDER paper (22 epochs on CADETS_E3, as in the paper). SPIDER's pretraining corpus includes the benign data of CLEARSCOPE_E3 (version 1 of the dataset: SPIDER was not pretrained again for v2) and optc_h201.

**Setup.** The strip above the leaderboard gives the PIDSMaker version and commit, the PyTorch, CUDA and PyG versions and the GPU of the runs. The runs shared three servers with an NVIDIA A100 80 GB GPU each, so wall times are indicative. The configs of a sweep share their artifacts: the first config builds the graphs, the next ones reuse them, and the five runs of a config share its features.

## Versions

The leaderboard is versioned. A new version (new systems, datasets, search or release of PIDSMaker) gets its own page data, its own folder on Hugging Face (`v1/`, `v2/`) and its own W&B tag (`v1`, `v2`), and the earlier versions stay available: a version is final once its sweeps are complete. The **Version** item of the strip above the leaderboard shows the version on screen, and becomes a menu when there are several; `?version=v1` in the URL opens a given version.

| Version | Results | What changed |
|---|---|---|
| **v2** (Dec 2026) | 162 | The 36 jobs of CLEARSCOPE_E3 and CLEARSCOPE_E5 were run again on [version 2 of these datasets](../getting-started/installation.md#versions-of-the-datasets). In version 1, the remote address and port of their netflows were the first two characters of the netflow's UUID. The code, search and seeds are those of v1, and so are the results of the seven other datasets. |
| **v1** (Dec 2026) | 162 | 18 systems tuned on 9 datasets. |

Each version records the PIDSMaker commit of its runs (in the strip, and in the `meta.json` of each model). `--tuned` loads the tuned configs of the latest version. Those of v1 are in PIDSMaker 6.0.0 (`config/tuned_baselines` at the tag `6.0.0`), and its ClearScope results need version 1 of these datasets (`pidsmaker download CLEARSCOPE_E3 --version 1`).

## Reproducibility

Every result can be checked at three levels:

<div class="grid cards" markdown>

-   :lucide-download:{ .lg .middle } __Evaluate the weights__ · minutes

    ---

    Load the published weights of a run and evaluate them, without training.

    [:octicons-arrow-right-24: Evaluate the published weights](#evaluate-the-published-weights)

-   :lucide-rotate-ccw:{ .lg .middle } __Retrain a config__ · minutes to hours

    ---

    Train the tuned config from scratch, once or with the five seeds.

    [:octicons-arrow-right-24: Retrain a config](#retrain-a-config)

-   :lucide-search:{ .lg .middle } __Rerun the search__ · hours to days

    ---

    Replay the five configs of a system and dataset, and the selection of the best one.

    [:octicons-arrow-right-24: Rerun the search](#rerun-the-search)

</div>

### What is published

- **The best model of each system on each dataset**, on Hugging Face in [`pidsmaker/leaderboard`](https://huggingface.co/pidsmaker/leaderboard), one folder per version, then per dataset and system (`v2/THEIA_E3/velox/`, ...):
    - `weights/run_<i>/`: the weights of the best epoch of each of the five runs, and `weights/featurization/`: the models of the featurization (word2vec, FastText, ...), shared by the runs;
    - `command.txt` and `config.yml`: the command of the config and its resolved config;
    - `metrics.json`: all the metrics, with their mean, std, min and max over the runs, and those of each run;
    - `meta.json`: the PIDSMaker commit, the versions of Python, PyTorch, PyG and CUDA, the GPU, the seeds and the best epoch of each run;
    - `scores/run_<i>/`: the score of every test edge (`edge_scores.parquet`) or node (`node_scores.parquet`), with its labels, to analyze the detections without running anything;
    - `distribution*.svg`: the distribution of the scores of each run, benign vs attack.
- **Every run of every sweep**, on Weights & Biases in [`pidsmaker-bench/leaderboard`](https://wandb.ai/pidsmaker-bench/leaderboard): the metrics of each epoch and the distribution of its scores, one run per config, grouped by job (`<system>__<dataset>`) and tagged with their versions (`v1`, `v2`: the runs of the datasets that did not change have both), and `best` and `default`.
- **The tuned config** of each system and dataset, in `config/tuned_baselines/<dataset>/tuned_<system>.yml`, loaded with `--tuned`.

On the leaderboard, open a system: each dataset links to its folder on Hugging Face and to its runs on W&B.

### Evaluate the published weights

Download the folder of a result:

```shell
hf download pidsmaker/leaderboard --include "v2/THEIA_E3/velox/*" --local-dir leaderboard
```

`--from_weights` loads the weights of `weights/<system>/<dataset>/` in PIDSMaker instead of training them, so it needs a clone of PIDSMaker [installed from source](../getting-started/installation.md#1-install-pidsmaker). From the root of the clone, copy the weights of one run there, with the featurization models, and evaluate them with the training seed of the run (run *i* uses seed *i* − 1, see `meta.json`):

```shell
B=leaderboard/v2/THEIA_E3/velox
mkdir -p weights/velox/THEIA_E3
cp -r $B/weights/run_1/. weights/velox/THEIA_E3/
[ -d $B/weights/featurization ] && cp -r $B/weights/featurization weights/velox/THEIA_E3/
pidsmaker velox THEIA_E3 --tuned --training.seed=0 --from_weights --artifact_dir=artifacts_weights/
```

The graphs and features are built from the dataset, the training is skipped, and the evaluation gives the metrics of that run in `metrics.json` (`runs[0]`). They are identical for most systems; MAGIC, OCR-APT and R-Caid differ in the last digits, from the non-deterministic GPU operations of their inference. Use an artifact folder without a trained run of the same config (here `artifacts_weights/`): otherwise its cached results are reused instead of the weights.

### Retrain a config

Train the tuned config from scratch, with training seed 0 (the first run):

```shell
pidsmaker velox THEIA_E3 --tuned
```

Or the five runs, with their mean and standard deviation, as on the leaderboard:

```shell
pidsmaker velox THEIA_E3 --tuned --experiment=run_n_times \
    --experiment.uncertainty.deep_ensemble.iterations=5 \
    --experiment.uncertainty.deep_ensemble.restart_from=training
```

`command.txt` has the same command with the hyperparameters written out instead of `--tuned`. For the same numbers, use the PIDSMaker commit and the versions of `meta.json`, and a GPU. The runs are seeded, but they use the non-deterministic GPU kernels of PyTorch (`training.deterministic: False`, faster), so retrained scores can differ slightly from the published runs, mostly within the standard deviation of the leaderboard. Use the `pidsmaker` command, which sets the environment of [reproducible runs](../reference/cli.md#reproducibility) like the runs of the leaderboard.

Velox + SPIDER also needs the path of the [SPIDER weights](../features/pretrained_encoders.md#pretrained-weights), which depends on the machine:

```shell
pidsmaker pretrained_velox THEIA_E3 --tuned --featurization.pretrained.weights_path=$PWD/weights/spider
```

### Rerun the search

`pidsmaker benchmark run leaderboard` runs the sweeps of the leaderboard: the five configs of each system and dataset, each trained five times. One job of it:

```shell
pidsmaker benchmark run leaderboard --systems velox --datasets THEIA_E3 --out bench/
pidsmaker benchmark leaderboard bench/
```

It gives the leaderboard of these sweeps (`bench/leaderboard/`) to compare with this one: the best config and its mean `adp_score`. When two configs are within a standard deviation of each other, the selection can go either way. To run all the systems and datasets, possibly on several machines, see [Replay the leaderboard](run-benchmark.md#replay-the-leaderboard).
