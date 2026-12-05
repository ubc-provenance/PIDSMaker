---
title: Pipeline
description: The seven stages of the PIDSMaker pipeline for provenance and network data, how each task is cached under a hash of its arguments, how to restart tasks, and the performance and disk usage of the pipeline.
---

# Pipeline

PIDSMaker breaks every system, provenance-based or network, into the same **seven stages**. Each stage is configured by a section of the system's YAML file in `config/`, so building a new system amounts to picking a method, and its arguments, for each stage.
{ .lead }

```mermaid
flowchart TB
    db[("Database<br/>provenance or network events")] --> prep
    subgraph prep ["Graph preparation"]
        direction LR
        C("<b>1#160;·#160;Construction</b><br/>time-window graphs") --> T("<b>2#160;·#160;Transformation</b><br/>optional") --> F("<b>3#160;·#160;Featurization</b><br/>node & edge features") --> B("<b>4#160;·#160;Batching</b><br/>features & batches")
    end
    prep --> det
    subgraph det ["Detection"]
        direction LR
        TR("<b>5#160;·#160;Training</b><br/>self-supervised model") --> E("<b>6#160;·#160;Evaluation</b><br/>threshold & metrics") --> TG("<b>7#160;·#160;Triage</b><br/>optional")
    end
    det --> out(["Alerts, metrics & figures"])

    classDef stage fill:#e5602a1f,stroke:#e5602a,stroke-width:1.5px;
    classDef optional fill:#e5602a0d,stroke:#e5602a,stroke-width:1.5px,stroke-dasharray:5 4;
    classDef io fill:#5f708022,stroke:#5f7080,stroke-width:1.5px;
    class C,F,B,TR,E stage;
    class T,TG optional;
    class db,out io;
    style prep fill:#5f70800a,stroke:#5f708059,stroke-width:1px
    style det fill:#5f70800a,stroke:#5f708059,stroke-width:1px
```


## The stages

<ol class="pm-steps" markdown>
<li markdown>**Construction** (`construction`): reads the events of the dataset from its database (Parquet files, queried with DuckDB), optionally [cleans](../reference/cleaning.md) them, and builds one graph per time window (e.g. 15 minutes). The dataset's schema (`pidsmaker/config/schemas.py`) defines its node types, edge types and event attributes.</li>
<li markdown>**Transformation** (`transformation`): optional transformations of the graphs, applied in sequence: making them undirected, turning them into DAGs, building the R-Caid pseudo-graph, merging repeated edges into weighted edges (`merge_edges`), or injecting synthetic attacks.</li>
<li markdown>**Featurization** (`featurization`, then `feat_inference`): learns a text embedding model on the labels of the entities (word2vec, doc2vec, FastText, hierarchical hashing, a [pretrained encoder](../features/pretrained_encoders.md)...) and embeds every node, or uses label-free features (`only_type`, `only_ones`). The attributes of events, if the dataset has any, are encoded as edge features.</li>
<li markdown>**Batching** (`batching`): selects the node and edge features, and builds the batches given to the model: [global, intra-graph and inter-graph batching](../features/batching.md), TGN neighbor sampling.</li>
<li markdown>**Training** (`training`): trains the encoder and the self-supervised objective on benign graphs, then computes the losses on the validation and test graphs.</li>
<li markdown>**Evaluation** (`evaluation`): turns losses into anomaly scores, picks a threshold on the validation set, and computes the metrics at the node, edge, time-window, queue or host level. See [Evaluation & labeling](evaluation.md).</li>
<li markdown>**Triage** (`triage`): optional post-processing of node-level detections, to reconstruct attack paths (DepImpact) or anomalous subgraphs (OCR-APT) and reduce false positives. See [Triage](../features/triage.md).</li>
</ol>

The methods available at each stage, and all their arguments, are listed in the [Reference](../reference/tasks.md).

## Provenance and network views

The same stages build provenance-based IDSs (PIDSs) and network IDSs (NIDSs). What changes is the data that flows through them, and the components that the systems of each family use by default:

<div class="pm-families" markdown>

| Stage | Provenance (e.g. Orthrus on `CADETS_E3`) | Network (e.g. Euler or LARES on `LANL`) |
|---|---|---|
| **Construction** | System events between processes, files and netflows, typed by system call (`EVENT_READ`, `EVENT_CONNECT`...). Raw data can be [cleaned](../reference/cleaning.md). | Authentications or flows between hosts, typed by their `operation` (`LogOn`, `FLOW_START`...) or by a categorical attribute (`construction.edge_type=logon_type`). `construction.operations` and `construction.drop_noise_events` select the events, and `construction.benign_training` drops the labelled malicious events of the train and val dates. |
| **Transformation** | Usually none; `undirected` (NodLink), `rcaid_pseudo_graph` (R-Caid). | `merge_edges`: the repeated edges of a window become one edge weighted by its count, optionally with aggregated attributes (counts per value, mean and std). |
| **Featurization** | Text embeddings of the labels of entities: file paths, command lines, IP addresses and ports. | Hosts only have a name or an ID (e.g. `C1065` in LANL): NIDSs use `only_type` or `only_ones`, and learn the identity of each host in the encoder. Event attributes are encoded as edge features: one-hot categorical and log-scaled numeric attributes, selected with `feat_inference.edge_attributes`. |
| **Batching** | Node features `node_emb,node_type`; edge features `edge_type` or TGN messages. | Edge features `edge_attrs` (Argus, LARES, E-GraphSAGE, Anomal-E). |
| **Training** | Predict the type of edges or nodes, or reconstruct node features. | Link prediction against negative edges (`predict_edge_contrastive`), edge autoencoder, Deep Graph Infomax; host identity and snapshot encoders (`node_id_embedding`, `snapshot_gru`). |
| **Evaluation** | Per node, against the attack nodes listed in ground-truth files (`node_evaluation`). | Per edge, against the malicious events labelled in the dataset (`edge_evaluation`), or host-centered (`host_two_stage_evaluation`). Epochs can be selected without labels (`best_val_score`, `last_epoch`). |
| **Triage** | DepImpact or OCR-APT subgraphs, from the detected nodes. | Not used: triage starts from node-level detections, and NIDSs detect edges. |

</div>

These are the defaults of each family, not restrictions: components work on both kinds of datasets, except those that need several node types or event attributes. See [Running across families](systems.md#running-across-families) and the [components of each system](systems.md#components-at-a-glance).

## Where the code lives

```text title="Main files of the pipeline"
config/                         # one YAML file per system
├── orthrus.yml
├── kairos.yml
└── ...
pidsmaker/
├── main.py                     # the only entry point of the framework
├── factory.py                  # builds encoders, decoders, objectives from the config
├── config/
│   ├── config.py               # all available arguments (TASK_ARGS) and datasets
│   ├── schemas.py              # node types, edge types and event attributes of datasets
│   └── pipeline.py             # config parsing, task hashing and restarts
└── tasks/
    ├── construction.py         # 1. read events + graph construction
    ├── transformation.py       # 2. graph transformations
    ├── featurization.py        # 3. train the text embedding model
    ├── feat_inference.py       # 3. embed the nodes
    ├── batching.py             # 4. batch construction, neighbor sampling
    ├── training.py             # 5. GNN training + inference
    ├── evaluation.py           # 6. thresholding, metrics and plots
    └── triage.py               # 7. optional attack reconstruction
```

## Caching of tasks

PIDSMaker computes a hash for each task from its arguments **and the arguments of all the tasks before it**. When a task completes, its outputs are saved on disk in a folder named after this hash.
On the next run, PIDSMaker recomputes the hashes: if a folder already exists, the task is skipped and its outputs are reused.

For example, running the same config twice skips every task the second time. Changing the text embedding size, `featurization.emb_dim`, leaves the hashes of `construction` and `transformation` unchanged: their outputs are reused, and the pipeline resumes from `featurization`.

```mermaid
flowchart LR
    A(construction) --> B(transformation) --> C(featurization) --> D(feat_inference) --> E(batching) --> F(training) --> G(evaluation) --> H(triage)
    classDef cached fill:#e5602a22,stroke:#e5602a;
    class A,B cached;
```

<small>With `--featurization.emb_dim=64`: the highlighted tasks are reused, the others run again.</small>

Arguments added in new versions of PIDSMaker are left out of the hash while they keep their default value, so the outputs computed before they existed are still reused after an update.

!!! warning "Avoid concurrent runs with identical early tasks"
    If two runs with the same `construction` arguments and dataset start at the same time, they write to the same folder. Start the first run and wait until its shared tasks are done before launching the others, or use `--restart_from_scratch`.

## Forcing a restart

Tasks are cached under a hash of their **arguments**, not of the code. After changing the code of a task, re-run the pipeline from it with `--force_restart`, which overwrites the cached outputs of that task and the next ones:

```shell
pidsmaker orthrus CADETS_E3 --force_restart=featurization
```

To run the whole pipeline without touching previous outputs, use `--restart_from_scratch`: the outputs go to a new folder named after a random hash. They can't be found again from the arguments, so they are deleted at the end of the run.

## Performance

These options change neither the results nor the task hashes:

| Option | Effect |
|---|---|
| `--num_workers N` | Processes that build the graphs of each day, and transform the graphs of the time windows, in parallel (default: `min(8, #CPUs)`). Fewer processes use less memory. |
| `--no_shared_node_features` | During training, node features are stored once in a shared table, and each batch only holds node IDs: this divides the RAM of the loaded graphs by about 4 to 6, for about 10% more time per epoch and 1 GB of GPU memory. This flag stores them per batch instead (for debugging). Configs whose node features depend on the graph (`only_ones`, `edges_distribution`), heterogeneous graphs, inter-graph batching and multi-dataset training always store them per batch. |

Datasets are always read in the same order (events sorted by `timestamp_rec, event_uuid`), so graphs, features and batches do not change from one run to the next.

The measured time, memory and disk of every system are on [Resource usage](benchmark.md).

??? info "Speed-ups of PIDSMaker 5.0"
    The pipeline of version 5.0 was optimized without changing its outputs: graphs, features, batches, losses and metrics are identical to those of previous versions (GPU training is not bit-deterministic, so a few losses can differ by about 0.0001). Full runs from scratch, before and after ([PR #77](https://github.com/ubc-provenance/PIDSMaker/pull/77), A100 80 GB GPUs for the CADETS_E3 and OpTC runs, peak RAM of the largest process):

    | Run | Wall time | Peak RAM | Disk |
    |---|---|---|---|
    | Orthrus, THEIA_E5 | ~3.4 h → ~61 min | 370 → 16.6 GB | |
    | Orthrus, CADETS_E3 | 42 → 20 min | 47 → 4.8 GB | 9.7 → 2.2 GB |
    | Orthrus, optc_h201 | 95 → 29 min | 128 → 11.1 GB | 25.9 → 8.1 GB |
    | Kairos, CADETS_E3 | 72 → 30 min | 14.4 → 4.7 GB | 4.5 → 1.6 GB |
    | Kairos, optc_h501 | 191 → 39 min | 37 → 10.0 GB | 13.6 → 5.7 GB |

    On the network datasets ([PR #78](https://github.com/ubc-provenance/PIDSMaker/pull/78)), LARES on `OPTC_NET` went from more than 2 h to 15 min end to end.

## Disk usage

Each task keeps its outputs on disk, and evaluation keeps those of every epoch. To keep only the outputs of the best epoch once the pipeline has finished:

```shell
pidsmaker orthrus CADETS_E3 --keep_best_epoch_only
```

Stats and plots are kept for every epoch, but re-running evaluation afterwards only considers the kept epoch.

Outputs are stored in compact formats: graphs as compressed column arrays (`torch.load` on a graph file still returns a networkx graph), node features once per node rather than once per edge, and losses as compressed `.npz` files. Artifact folders of earlier versions still load.
