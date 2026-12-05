---
title: Instability
description: Measure and reduce the run-to-run instability of provenance and network IDSs with run_n_times and stable_optim.
---

# Instability

Systems trained with self-supervised learning, provenance-based (PIDSs) and network (NIDSs) alike, are **unstable**: running the same config with another random seed, or with slightly different hyperparameters, often gives very different detection results.
{ .lead }

Three factors contribute:

- **Self-supervised learning.** Detectors model normal behavior without attack labels: small variations in what they learn as normal change what they flag.
- **Random initialization** of the weights leads to different optimization trajectories.
- **Stochastic training**: mini-batch and negative sampling, dropout...

For example, on LANL, whether LARES selects the root attacker in the first stage of its paper's evaluation depends on the seed and the epoch (see the header of `config/lares.yml`), and on `OPTC_NET`, label-free epoch selection picks a nearly arbitrary epoch (see [Systems](../guide/systems.md#results-and-reproducibility)).

Each run is seeded, so the same command gives nearly the same results twice (the GPU kernels of most configs are not deterministic, `training.deterministic: False`). Instability shows across seeds: measure it before drawing conclusions.

## Measuring instability

`--experiment=run_n_times` runs the pipeline several times with the same config and different seeds, and reports statistics across runs:

```shell
pidsmaker orthrus CADETS_E3 --wandb --background --experiment=run_n_times
```

### Configuration

The experiment is defined in `config/experiments/uncertainty/run_n_times.yml`:

```yaml
training_loop:
  run_evaluation: each_epoch

experiment:
  used_method: uncertainty
  uncertainty:
    deep_ensemble:
      method: increasing_seed      # a new seed at each run
      iterations: 5                # number of runs
      restart_from: featurization  # task to restart from
```

| Parameter | Description |
|-----------|-------------|
| `method` | `increasing_seed`: run *i* adds *i* to the seeds of the `restart_from` task and of the tasks after it: with `featurization`, the seeds of the featurization and of the training; with `training`, the seed of the training. `same_seed`: every run uses the same seed, so the variance only comes from non-deterministic operations. |
| `iterations` | Number of times to run the pipeline (default: 5) |
| `restart_from` | The pipeline stage to restart from for each iteration. Earlier stages (e.g., `construction`) are computed once and reused. |

Any value can be overridden from the CLI, e.g. `--experiment.uncertainty.deep_ensemble.iterations=10`.

`restart_from: training` reuses the features of the first run and only varies the training seed (as the [Leaderboard](../guide/leaderboard.md)); `featurization` also varies the seed of the text embedding model.

### Reported metrics

Each metric is reported in three variants:

| Suffix | Description |
|--------|-------------|
| `*_mean` | Mean value across all runs |
| `*_std` | Standard deviation across runs |
| `*_std_rel` | Relative standard deviation, in percent (100 × std / mean), useful for comparing instability across metrics with different scales |

The metrics of the runs with the lowest and highest ADP are also logged with the `_min` and `_max` suffixes, the best run is logged under the plain metric names, and all runs are saved in `uncertainty_exp/method_to_metrics.pkl` in the evaluation folder.

With `--metrics_file=<path>`, all of them (and the metrics of each run) are also written to a JSON file. To compare systems by their mean and std over seeds, [`pidsmaker benchmark run ... --run_n_times N`](../guide/run-benchmark.md#mean-and-std-over-seeds) runs this experiment for every config of a benchmark and ranks them by `adp_score_mean`.

### Other experiments

`config/experiments/uncertainty/` provides other ways to perturb runs. Each key under `experiment.uncertainty` is a method, run one after the other:

| Experiment | Method | What changes between runs |
|---|---|---|
| `run_n_times` | `deep_ensemble` | The random seed (see above) |
| `run_n_times_hyperparameters` | `hyperparameter` | Each hyperparameter of `hyperparameters` (`lr`, `num_epochs`, `text_h_dim`, `gnn_h_dim`) is moved by a relative step of ±`delta`, e.g. −40%, −20%, 0, +20%, +40% with 5 iterations (must be odd) |
| `uncertainty` | all four | Runs `hyperparameter`, `mc_dropout`, `deep_ensemble` and `bagged_ensemble` in turn |

`mc_dropout` adds dropout of rate `dropout` to every layer of the encoder and keeps it active at inference, so each run makes different predictions. `bagged_ensemble` is meant to train on a growing number of training days, starting at `min_num_days`.

```shell
pidsmaker orthrus CADETS_E3 --wandb --background --experiment=run_n_times_hyperparameters
```

To run a single method, write your own YAML in `config/experiments/uncertainty/` and pass its name to `--experiment`. All arguments are listed in the [Tasks reference](../reference/tasks.md#experiments).

## Reducing instability

`training.stable_optim: True` trains the detector with an optimization setup designed to reduce the variance between runs:

- **AdamW** (betas 0.9 and 0.99, weight decay 0.02) instead of Adam. `training.weight_decay` is then ignored.
- **Learning rate schedule:** a linear warmup over the first 5% of the training steps, then a cosine decay down to 10% of `training.lr`.
- **Gradient clipping** to a norm of 1.0.

It is off by default, and on in the [pretrained encoder](pretrained_encoders.md) configs. It can be enabled for any system, for example with `run_n_times` to measure its effect on the `*_std` metrics:

```shell
pidsmaker orthrus CADETS_E3 --wandb --background --training.stable_optim=True --experiment=run_n_times
```

## Recommendations

- Run each config at least 3 to 5 times, and report the mean and standard deviation rather than a single run.
- Treat differences within a standard deviation as not significant.
- Validate a single run with good metrics over several seeds before relying on it.
