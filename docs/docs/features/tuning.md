---
title: Hyperparameter tuning
description: Tune PIDSMaker systems with W&B sweeps (grid, random or Bayesian search), per dataset or across datasets, and run them with their tuned hyperparameters.
---

# Hyperparameter tuning

The default configs hold the hyperparameters of the papers, which are rarely the best ones on every dataset. PIDSMaker tunes a system with [W&B sweeps](https://docs.wandb.ai/guides/sweeps/): each run of a sweep reuses the [cached tasks](../guide/pipeline.md#caching-of-tasks) its arguments don't change, so a learning rate search never rebuilds the graphs.
{ .lead }

!!! tip "Automated search and selection"
    [`pidsmaker benchmark`](../guide/run-benchmark.md) runs a fixed coordinate search for many systems and datasets at once, over several seeds, selects the best config of each, and writes the tuned configs. W&B sweeps are more flexible: any parameters, grid, random or Bayesian search.

Tuning files and tuned configs live in `config/`: [install PIDSMaker from source](../getting-started/installation.md#1-install-pidsmaker) to add your own, and log in to W&B (`wandb login`).

## Tune on one dataset

Write the sweep in the [W&B syntax](https://docs.wandb.ai/guides/sweeps/define-sweep-configuration/). For a system `my_system` (`config/my_system.yml`) on `THEIA_E3`, create `config/experiments/tuning/systems/theia_e3/tuning_my_system.yml`:

``` yaml title="tuning_my_system.yml"
method: grid # (1)!

parameters:
  training.lr:
    values: [0.001, 0.0001]
  training.node_hid_dim:
    values: [32, 64, 128, 256]
  featurization.used_method:
    values: [fasttext, word2vec]
```

1.  Or `random` and `bayes` (see the [`method` key](https://docs.wandb.ai/guides/sweeps/sweep-config-keys/#method)).

Then start the sweep with `--tuning_mode=hyperparameters`:

``` shell
pidsmaker my_system THEIA_E3 --wandb --background --tuning_mode=hyperparameters
```

The sweep file is found from the names of the dataset and the system. Without one, PIDSMaker uses `config/experiments/tuning/systems/default/tuning_default_baselines.yml`. The parameters of the sweep override those of `config/my_system.yml`, and command-line arguments override both.

Name each sweep (`--exp`) and give it a project (`--project`) to find it later in W&B:

``` shell
pidsmaker my_system CADETS_E3 --wandb --background \
    --tuning_mode=hyperparameters \
    --exp=bench_fasttext_word2vec \
    --project=best_featurization_method
```

## Use one sweep on all datasets

`--tuning_file_path` sets the sweep file instead, relative to `config/experiments/tuning/` (without the extension). For example, with `config/experiments/tuning/systems/default/tuning_my_system_all_datasets.yml`:

``` shell
for dataset in CLEARSCOPE_E3 CADETS_E3 THEIA_E3 CLEARSCOPE_E5 THEIA_E5 CADETS_E5; do
    pidsmaker my_system $dataset --wandb --restart_from_scratch \
        --tuning_mode=hyperparameters \
        --tuning_file_path=systems/default/tuning_my_system_all_datasets
done
```

## Keep the best hyperparameters

Once the sweep has finished, sort its runs in W&B by the metric you care about:

![W&B sweep](../img/sweep_sorted.png)

Write the hyperparameters of the best run in `config/tuned_baselines/<dataset>/tuned_my_system.yml`, one file per dataset:

``` yaml title="config/tuned_baselines/cadets_e3/tuned_my_system.yml"
featurization:
  used_method: word2vec

training:
  lr: 0.0001
  node_hid_dim: 128
```

If the same hyperparameters work on all datasets, set them in `config/my_system.yml` instead.

!!! warning
    Selecting the best run on the test metrics overestimates what tuning achieves without attack labels, and a single run per config is subject to [instability](instability.md): compare configs over several seeds.

## Run a tuned system

`--tuned` loads `config/tuned_baselines/<dataset>/tuned_<system>.yml` on top of the system's config:

``` shell
pidsmaker my_system CADETS_E3 --wandb --background --tuned
```

The repository ships the tuned configs of the [Leaderboard](../guide/leaderboard.md), and the OpTC settings of LARES and Argus, whose defaults are those of LANL:

``` shell
pidsmaker lares OPTC_NET --tuned
```
