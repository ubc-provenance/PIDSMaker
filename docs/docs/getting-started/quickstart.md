---
title: Quickstart
description: Run the existing provenance-based and network IDSs on the supported datasets, override their arguments and read their results.
---

# Quickstart

Run the existing systems, provenance-based (PIDSs) and network (NIDSs), change their arguments, and find their results.
{ .lead }

!!! note "Before you start"
    Complete the [installation](installation.md). The `pidsmaker` command runs from any folder.

## Your first run

Every run takes two positional arguments, a **system** and a **dataset**:

```shell
pidsmaker SYSTEM DATASET [--arg=value ...]
```

`SYSTEM`
:   The name of a YAML config in `config/`, which describes the full pipeline of a system ([compare them](../guide/systems.md)):

    - <span class="pm-family pm-family--prov">Provenance</span> `velox` `orthrus` `kairos` `magic` `flash` `nodlink` `rcaid` `threatrace` `ocrapt` `prographer` `shadewatcher` `captain`
    - <span class="pm-family pm-family--net">Network</span> `euler` `argus` `jbeil` `lares` `egraphsage` `anomal_e`
    - or [your own](../guide/tutorial.md).

`DATASET`
:   A dataset, [downloaded](installation.md#2-download-the-datasets) on first use ([details](../guide/datasets.md)):

    - <span class="pm-family pm-family--prov">Provenance</span> `CADETS_E3` `THEIA_E3` `CLEARSCOPE_E3` `FIVEDIRECTIONS_E3` `TRACE_E3` `CADETS_E5` `THEIA_E5` `CLEARSCOPE_E5` `FIVEDIRECTIONS_E5` `TRACE_E5` `optc_h201` `optc_h501` `optc_h051` `ATLASV2_EDR` `CARBANAKV2_EDR`
    - <span class="pm-family pm-family--net">Network</span> `LANL` `OPTC_NET`

Any system runs on both kinds of datasets, with [a few exceptions](../guide/systems.md#running-across-families). For example:

<div class="pm-families" markdown>

=== "Provenance"

    Velox on CADETS E3, which looks for the processes, files and netflows of the attacks:

    ```shell
    pidsmaker velox CADETS_E3
    ```

=== "Network"

    Euler on LANL, which looks for the authentications of the red team:

    ```shell
    pidsmaker euler LANL
    ```

</div>

PIDSMaker loads the config (e.g. `config/velox.yml`), applies your arguments, and runs the [seven stages of the pipeline](../guide/pipeline.md) one after the other. From a clone of the repository, `python pidsmaker/main.py SYSTEM DATASET` is equivalent, without the settings of [reproducible runs](../reference/cli.md#reproducibility).

## Ways to run

=== "Shell"

    Logs are printed to the terminal. Good for quick tests and debugging.

    ```shell
    pidsmaker SYSTEM DATASET
    ```

=== "Shell + W&B"

    Same, but logs, metrics and figures are also sent to [Weights & Biases](installation.md#3-log-in-to-weights-biases).

    ```shell
    pidsmaker SYSTEM DATASET --wandb
    ```

=== "Background + W&B"

    Recommended for research and for running several experiments in parallel. The run continues after you close the terminal or log out, and logs to W&B. The command prints the path of its log file, in the current folder:

    ```shell
    pidsmaker SYSTEM DATASET --wandb --background
    tail -f pidsmaker_SYSTEM_DATASET_*.log   # follow the logs
    ```

## Change arguments

Every argument of the YAML config can be overridden from the command line with its dotted path. Command-line arguments take precedence over the YAML file:

<div class="pm-families" markdown>

=== "Provenance"

    ```shell
    pidsmaker kairos CADETS_E3 \
      --training.node_hid_dim=128 \
      --batching.intra_graph_batching.tgn_last_neighbor.tgn_neighbor_size=10
    ```

=== "Network"

    ```shell
    pidsmaker euler LANL \
      --construction.time_window_size=60.0 \
      --training.decoder.predict_edge_contrastive.neg_ratio=5
    ```

</div>

Components are swapped the same way. For example, Orthrus with doc2vec instead of word2vec, and 3 GraphSAGE layers instead of 2 attention layers:

```shell
pidsmaker orthrus CADETS_E3 \
  --featurization.used_method=doc2vec \
  --featurization.emb_dim=128 \
  --training.encoder.used_methods=tgn,sage \
  --training.encoder.sage.num_layers=3
```

To keep a variant, write it as a new config in `config/` ([installed from source](installation.md#1-install-pidsmaker)). `_include_yml` inherits from an existing system, so the file only holds what changes. For example, MAGIC with node type prediction and the threshold of NodLink:

```yaml title="config/my_system.yml"
_include_yml: magic

training:
  decoder:
    used_methods: predict_node_type
    predict_node_type:
      node_mlp:
        architecture_str: linear(0.5) | relu

evaluation:
  node_evaluation:
    threshold_method: nodlink
```

```shell
pidsmaker my_system CADETS_E3
```

All arguments are listed in the [Reference](../reference/tasks.md). The flags that are not part of the config (`--wandb`, `--cpu`, `--force_restart`...) are listed in [Command line](../reference/cli.md).

!!! tip "Re-running is cheap"
    Each task of the pipeline is cached on disk under a hash of its arguments. When you change `--training.lr`, graph construction and featurization are reused, and only training and evaluation run again. See [Caching of tasks](../guide/pipeline.md#caching-of-tasks).

## GPU or CPU

By default, PIDSMaker runs on the GPU `cuda:0`. If no GPU is found, it falls back to the CPU and prints a warning. To force the CPU:

```shell
pidsmaker velox CADETS_E3 --cpu
```

## Results

At the end of the `evaluation` task, the metrics are printed in the logs and, with `--wandb`, sent to W&B with figures (score distributions, detected attacks...). The main ones:

| Metric | Meaning |
|---|---|
| `precision`, `recall`, `fscore`, `mcc` | Classification of the samples as malicious, with the threshold chosen on validation data |
| `tp`, `fp`, `tn`, `fn` | Confusion matrix |
| `ap`, `auc` | Average precision and ROC AUC of the anomaly scores, independent of the threshold |
| `adp_score` | Attack Detection Precision: 1.0 when every attack is detected before any false positive |
| `discrimination` | How far the attacks stand out from the most suspicious benign samples |

Provenance systems classify nodes by default, network systems edges (authentications or flows). How samples are labeled, how thresholds are chosen and how each metric is computed is explained in [Evaluation & labeling](../guide/evaluation.md). All the files of a run are written to the artifact folder (see [Where files are stored](installation.md#paths)).

## Next steps

<div class="grid cards" markdown>

-   :lucide-workflow:{ .lg .middle } __Understand the pipeline__

    ---

    How the seven stages fit together, and how caching speeds up experiments.

    [:octicons-arrow-right-24: Pipeline](../guide/pipeline.md)

-   :lucide-shield:{ .lg .middle } __Compare the systems__

    ---

    The provenance and network systems side by side, and which datasets each one runs on.

    [:octicons-arrow-right-24: Systems](../guide/systems.md)

-   :lucide-trophy:{ .lg .middle } __See how they rank__

    ---

    Every system tuned on nine datasets, with the commands and weights of each result.

    [:octicons-arrow-right-24: Leaderboard](../guide/leaderboard.md)

-   :lucide-flask-conical:{ .lg .middle } __Measure instability__

    ---

    Run a system several times and report the mean and standard deviation.

    [:octicons-arrow-right-24: Instability](../features/instability.md)

-   :lucide-sliders-horizontal:{ .lg .middle } __Tune a system__

    ---

    Grid, random or Bayesian sweeps with W&B.

    [:octicons-arrow-right-24: Hyperparameter tuning](../features/tuning.md)

-   :lucide-graduation-cap:{ .lg .middle } __Build your own system__

    ---

    Write a new encoder and a new YAML config, and evaluate them.

    [:octicons-arrow-right-24: Tutorial](../guide/tutorial.md)

</div>
