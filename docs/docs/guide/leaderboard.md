---
title: Leaderboard
description: The systems of PIDSMaker ranked by their attack detection precision (ADP) on the DARPA TC datasets, after tuning their learning rate and width, with the tuned hyperparameters, configs and commands of every run.
---

# Leaderboard

The systems of PIDSMaker ranked by their [ADP](evaluation.md#metrics) on five DARPA TC datasets, after a small hyperparameter search on each dataset. Open a system for its tuned hyperparameters, metrics, full config and the command that reproduces each run.
{ .lead }

<div class="pm-ladder" markdown="0">
  <div class="pm-lb-skeleton" aria-label="Loading the leaderboard"><span></span><span></span><span></span></div>
  <noscript>The leaderboard needs JavaScript.</noscript>
</div>

All values are also in [`leaderboard.csv`](../assets/leaderboard/leaderboard.csv), one row per system and dataset.

## Methodology

**Datasets.** The ranking uses CADETS_E3, THEIA_E3, CLEARSCOPE_E3, CLEARSCOPE_E5 and THEIA_E5 ([DARPA TC](datasets.md#darpa-tc)). The results on OpTC and ATLASv2 are listed apart, under *Other datasets*, and are not part of the ranking.

**Search.** Each system starts from its default config, the hyperparameters of its paper. On each dataset, the search tries:

1. the learning rate `training.lr` at 0.1×, 1× and 10× the default;
2. at the best learning rate, the width `training.node_hid_dim` at 0.5× and 2× the default. `training.node_out_dim` follows when it equals `node_hid_dim` by default.

That is five configs per system and dataset. The best config has the highest `adp_score`; ties go to the higher discrimination, then to the default config. Each config is trained once, with seed 0.

**Ranking.** Systems are ranked by their mean `adp_score` over the five datasets. A system that does not have all five yet shows its coverage (for example 3/5) and comes after the complete ones, ordered by its mean over the datasets it has. Its rank is provisional, and medals go to complete systems only. The *Default config* and *Gain* views rank the same way, on the scores of the default configs and on the gains of tuning.

!!! warning "Scores are optimistic"
    The best config is selected on the test set: the labels used to compute `adp_score` are also those that pick the config, and each config is trained with a single seed. The tuned scores are therefore an upper bound of what tuning achieves without attack labels, and small differences between systems can fall within seed-to-seed variation (see [Instability](../features/instability.md)). The scores of the default configs involve no selection on test labels.

**Systems.**

- The network systems (Argus, E-GraphSAGE and Anomal-E) run on these provenance datasets with `--batching.edge_features=edge_type`, as in the [Benchmark](benchmark.md) (see [Running across families](systems.md#running-across-families)). This argument is in their tuned configs.
- LARES and ProGrapher are not ranked: their evaluation produces no `adp_score`.
- **Velox + SPIDER** is Velox with node features from the frozen pretrained [SPIDER](../features/pretrained_encoders.md#spider) encoder (`pretrained_velox`). It is not tuned: it runs once per dataset with the hyperparameters of the SPIDER paper. SPIDER's pretraining corpus includes the benign data of CLEARSCOPE_E3.

**Setup.** The strip above the table gives the PIDSMaker version and commit, the PyTorch, CUDA and PyG versions and the GPU of the runs. The runs shared three servers with an NVIDIA A100 80 GB GPU each, so wall times are indicative. The configs of a sweep share their artifacts: the first config also builds the graphs and features, and the next ones reuse them.

## Reproducing a result

The tuned configs are in `config/tuned_baselines/<dataset>/tuned_<system>.yml`, loaded with `--tuned`:

```shell
pidsmaker velox THEIA_E3 --tuned
```

The `pidsmaker` command sets `PYTHONHASHSEED=0` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, like the runs of the leaderboard; with `python pidsmaker/main.py`, set them yourself. Velox + SPIDER also needs the path of the [SPIDER weights](../features/pretrained_encoders.md#pretrained-weights), which depends on the machine:

```shell
pidsmaker pretrained_velox THEIA_E3 --tuned --featurization.pretrained.weights_path=$PWD/weights/spider
```

The page and the tuned configs are generated from the results of the sweeps:

```shell
python scripts/leaderboard/build_leaderboard.py --results /path/to/tuning
```
