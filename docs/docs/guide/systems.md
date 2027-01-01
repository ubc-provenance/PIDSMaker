---
title: Systems
description: The provenance-based and network intrusion detection systems reimplemented in PIDSMaker, their papers, the components each one uses at every stage of the pipeline, and which datasets each one runs on.
---

# Systems

PIDSMaker reimplements state-of-the-art intrusion detection systems as YAML configs in `config/`: **provenance-based IDSs (PIDSs)**, which detect attacks in the system events of hosts, and **network IDSs (NIDSs)**, which detect them in the communications between hosts. All of them are described with the same components, so they can be compared side by side, any component can be swapped into any other system, and most systems run on [both kinds of datasets](#running-across-families).
{ .lead }

## Supported systems

| System | Data | Config | Paper |
|---|---|---|---|
| **Velox** | <span class="pm-family pm-family--prov">Provenance</span> | `velox` | [USENIX Security 2025](https://tfjmp.org/publications/2025-usenixsec-2.pdf){ .pm-chip .pm-chip--link title="Paper of Velox" } |
| **Orthrus** | <span class="pm-family pm-family--prov">Provenance</span> | `orthrus` | [USENIX Security 2025](https://www.usenix.org/system/files/conference/usenixsecurity25/sec25cycle1-prepub-103-jiang-baoxiang.pdf){ .pm-chip .pm-chip--link title="Paper of Orthrus" } |
| **CAPTAIN** | <span class="pm-family pm-family--prov">Provenance</span> | `captain` | [NDSS 2025](https://www.ndss-symposium.org/wp-content/uploads/2025-822-paper.pdf){ .pm-chip .pm-chip--link title="Paper of CAPTAIN" } |
| **OCR-APT** | <span class="pm-family pm-family--prov">Provenance</span> | `ocrapt` | [ACM CCS 2025](https://arxiv.org/pdf/2510.15188){ .pm-chip .pm-chip--link title="Paper of OCR-APT" } |
| **R-Caid** | <span class="pm-family pm-family--prov">Provenance</span> | `rcaid` | [IEEE S&P 2024](https://gangw.web.illinois.edu/rcaid-sp24.pdf){ .pm-chip .pm-chip--link title="Paper of R-Caid" } |
| **Flash** | <span class="pm-family pm-family--prov">Provenance</span> | `flash` | [IEEE S&P 2024](https://dartlab.org/assets/pdf/flash.pdf){ .pm-chip .pm-chip--link title="Paper of Flash" } |
| **Kairos** | <span class="pm-family pm-family--prov">Provenance</span> | `kairos` | [IEEE S&P 2024](https://arxiv.org/pdf/2308.05034){ .pm-chip .pm-chip--link title="Paper of Kairos" } |
| **MAGIC** | <span class="pm-family pm-family--prov">Provenance</span> | `magic` | [USENIX Security 2024](https://www.usenix.org/system/files/usenixsecurity24-jia-zian.pdf){ .pm-chip .pm-chip--link title="Paper of MAGIC" } |
| **NodLink** | <span class="pm-family pm-family--prov">Provenance</span> | `nodlink` | [NDSS 2024](https://arxiv.org/pdf/2311.02331){ .pm-chip .pm-chip--link title="Paper of NodLink" } |
| **ProGrapher** | <span class="pm-family pm-family--prov">Provenance</span> | `prographer` | [USENIX Security 2023](https://www.usenix.org/system/files/usenixsecurity23-yang-fan.pdf){ .pm-chip .pm-chip--link title="Paper of ProGrapher" } |
| **ThreaTrace** | <span class="pm-family pm-family--prov">Provenance</span> | `threatrace` | [IEEE TIFS 2022](https://arxiv.org/pdf/2111.04333){ .pm-chip .pm-chip--link title="Paper of ThreaTrace" } |
| **ShadeWatcher** | <span class="pm-family pm-family--prov">Provenance</span> | `shadewatcher` | [IEEE S&P 2022](https://jun-zeng.github.io/file/shadewatcher_paper.pdf){ .pm-chip .pm-chip--link title="Paper of ShadeWatcher" } |
| **LARES** | <span class="pm-family pm-family--net">Network</span> | `lares` | [ACSAC 2026](https://ora.ox.ac.uk/objects/uuid:07b7d2a5-91f8-4c37-a90c-4ca615b428a7/files/ss7526g13z){ .pm-chip .pm-chip--link title="Paper of LARES" } |
| **Argus** | <span class="pm-family pm-family--net">Network</span> | `argus` | [IEEE S&P 2024](https://doi.org/10.1109/SP54263.2024.00012){ .pm-chip .pm-chip--link title="Paper of Argus" } |
| **Jbeil** | <span class="pm-family pm-family--net">Network</span> | `jbeil` | [IEEE S&P 2024](https://doi.org/10.1109/SP54263.2024.00009){ .pm-chip .pm-chip--link title="Paper of Jbeil" } |
| **Euler** | <span class="pm-family pm-family--net">Network</span> | `euler` | [NDSS 2022](https://doi.org/10.14722/ndss.2022.24107){ .pm-chip .pm-chip--link title="Paper of Euler" } |
| **E-GraphSAGE** | <span class="pm-family pm-family--net">Network</span> | `egraphsage` | [IEEE/IFIP NOMS 2022](https://arxiv.org/abs/2103.16329){ .pm-chip .pm-chip--link title="Paper of E-GraphSAGE" } |
| **Anomal-E** | <span class="pm-family pm-family--net">Network</span> | `anomal_e` | [Knowledge-Based Systems 2022](https://arxiv.org/abs/2207.06819){ .pm-chip .pm-chip--link title="Paper of Anomal-E" } |

[Rule-based detection](../features/rules.md) (`rules`, and `rules_network` on network datasets) is also available, to compare them with a detector that has no model.

Run any of them with its config name and a dataset:

<div class="pm-families" markdown>

=== "Provenance"

    ```shell
    pidsmaker kairos CADETS_E3
    ```

=== "Network"

    ```shell
    pidsmaker euler LANL
    pidsmaker lares OPTC_NET --tuned   # OpTC hyperparameters of LARES
    ```

</div>

All systems are self-supervised and trained on benign data only. PIDSs flag the entities (processes, files, netflows) whose activity deviates from what they learned; NIDSs flag the authentications or flows that their model finds unlikely. E-GraphSAGE, originally a supervised edge classifier, is trained here with self-supervised link prediction like the other NIDSs. The header of each config (e.g. `config/kairos.yml`) describes the system and its differences with the original implementation. A config only holds the args that differ from those it includes with `_include_yml`: `config/default.yml`, which holds the default value of every arg, or another system.

## Components at a glance

How each system is configured at the main stages of the [pipeline](pipeline.md):

| System | Featurization | Encoder | Objective | Evaluation | Threshold |
|---|---|---|---|---|---|
| Velox | `word2vec` | `none` (linear layer) | `predict_edge_type` | `node_evaluation` | `max_val_loss` |
| Orthrus | `word2vec` | `tgn`, `graph_attention` | `predict_edge_type` | `node_evaluation` | `max_val_loss` + k-means |
| Kairos | `hierarchical_hashing` | `graph_attention`, `tgn` | `predict_edge_type` | `node_evaluation` | `max_val_loss` |
| MAGIC | `only_type` | `magic_gat` | `reconstruct_masked_features`, `predict_masked_struct` | `node_evaluation` | `magic` |
| Flash | `flash` | `sage` | `predict_node_type` | `node_evaluation` | `flash` |
| R-Caid | `doc2vec` | `rcaid_gat` | `predict_process_tag` | `node_evaluation` | `max_val_loss` |
| NodLink | `fasttext` | `sum_aggregation` | `reconstruct_node_features` | `node_evaluation` | `nodlink` |
| ProGrapher | `graph2vec` | `textrcnn` | `predict_snapshot_embedding` | `tw_evaluation` (or `node_evaluation`) | `max_val_loss` |
| ThreaTrace | `only_type` | `sage` | `predict_node_type` | `node_evaluation` | `threatrace` |
| OCR-APT | `ocrapt_features` | `rgcn_per_type` | `one_class` | `node_evaluation` | `ocrapt` |
| CAPTAIN | `none` | none (rules on propagated tags) | false alarms on benign days | `node_evaluation` | `fixed_zero` |
| ShadeWatcher | `word2vec` | `shadewatcher` (TransR + attentive GNN) | `predict_edge_contrastive` (`bpr` loss) | `node_evaluation` | `max_val_loss` |
| Euler | `only_type` | `gcn`, `node_id_embedding`, `snapshot_gru` | `predict_edge_contrastive` (uniform negatives) | `edge_evaluation` | `max_val_loss` |
| Argus | `only_type` | `argus`, `node_id_embedding`, `snapshot_gru` | `predict_edge_contrastive` (`ap` loss) | `edge_evaluation` | `max_val_loss` |
| Jbeil | `only_type` | `graph_attention`, `tgn` | `predict_edge_contrastive` (`tgn` negatives) | `edge_evaluation` | `max_val_loss` |
| LARES | `only_type` | `lares` | `autoencode_edge_embeddings` | `edge_evaluation` | `max_val_loss` |
| E-GraphSAGE | `only_ones` | `egraphsage` | `predict_edge_contrastive` (uniform negatives) | `edge_evaluation` | `max_val_loss` |
| Anomal-E | `only_ones` | `egraphsage` | `deep_graph_infomax` (PCA scores) | `edge_evaluation` | `max_val_loss` |

The two families mostly differ at both ends of the pipeline. Most PIDSs embed the textual labels of entities (file paths, command lines, IP addresses), and all are evaluated per node, against the attack nodes of the ground truth. Hosts have no such labels, only a name or an ID, so NIDSs learn an embedding of the identity of each host (`node_id_embedding`, `lares`) and rely on the attributes of events; they are evaluated per edge, against the malicious events labelled in the dataset.

Other stages:

- **Transformation.** R-Caid builds its pseudo-graph (`rcaid_pseudo_graph`: an edge from each file or socket root to each of its descendants, at most 16 roots per node) and NodLink makes graphs undirected (`undirected`). Euler, Argus, LARES, E-GraphSAGE and Anomal-E merge the repeated edges of each time window (`merge_edges`); Argus and LARES also aggregate the attributes of the merged events (`merge_edges.aggregate_attributes`). ShadeWatcher merges them per edge type (`merge_edges.per_edge_type`).
- **Edge features.** Velox, Orthrus and OCR-APT use the edge type; Kairos and Jbeil the TGN messages (`msg,time_encoding`); Argus, LARES, E-GraphSAGE and Anomal-E the event attributes (`edge_attrs`).
- **Epoch selection.** Most PIDSs and LARES report the epoch with the best ADP (`best_adp`, the default). Euler, Jbeil and E-GraphSAGE select it without labels, on validation link prediction (`best_val_score`), ProGrapher on the prediction error of the validation windows (`best_val_score`), and Argus and Anomal-E keep the last epoch (`last_epoch`). See [Choosing the reported epoch](evaluation.md#choosing-the-reported-epoch).
- **LARES** is evaluated per edge, to be ranked with the other systems. Its paper evaluates hosts in two stages and selects the best MCC: `--evaluation.used_method=host_two_stage_evaluation --evaluation.best_model_selection=best_mcc` (see [Host-centered evaluation](evaluation.md#host-centered-evaluation-lares)).
- **Triage.** OCR-APT extracts anomalous subgraphs from its detections (`triage.used_method: ocrapt_subgraph`).
- **ShadeWatcher** sees each edge both as an interaction between two entities and as a triple of a knowledge graph whose relation is the edge type, and adds the TransR loss of these triples to the BPR loss of the interactions (see the [`shadewatcher` encoder](../reference/encoders.md)). Entities are embedded from their features rather than one embedding per entity, as test entities are mostly unseen during training: add `node_id_embedding` to the encoders to also learn the identity of each entity.
- **CAPTAIN** has no neural network: it propagates integrity and confidentiality tags between entities, and raises an alarm when a tag falls below a threshold. Initial tags, propagation rates and thresholds are learned by gradient descent on the false alarms of the training days. It reads the event table rather than the graphs, but only the nodes of the graphs are scored, by the highest margin of their alarms below the threshold. It only runs on the DARPA TC datasets (see [CAPTAIN](#captain)).
- **ProGrapher** detects anomalous time windows: it embeds each window with graph2vec, and a TextRCNN predicts the embedding of each window from the previous ones (see [`textrcnn`](../reference/encoders.md) and [`predict_snapshot_embedding`](../reference/objectives.md)). It is evaluated per window, as in its paper (`tw_evaluation`, the default), or per node from its key indicators, to be compared with the other PIDSs (`--evaluation.used_method=node_evaluation`). Its graph2vec model is trained on the train split only; the paper embeds all snapshots, test included (`--featurization.training_split=all`).

The available methods for each column are listed in the reference: [Featurization](../reference/featurization.md), [Encoders](../reference/encoders.md), [Objectives](../reference/objectives.md) and [Tasks](../reference/tasks.md#stage-6-evaluation).

### CAPTAIN

CAPTAIN was tested on CADETS_E3 and THEIA_E3. The other DARPA TC datasets are accepted but untested, and the largest ones can need a lot of memory, as all the events of a split are loaded at once.

The published datasets miss some of the information used by the original implementation, so two options read it from additional tables:

- `--training.captain.event_details=True`: the arguments of system calls, the names of files at the time of each event and the second file of renamings. Without them, some alarms are never raised, and many files of CADETS_E3 have no name.
- `--training.captain.process_ids=True`: the system identifiers of processes. A process then inherits the tags of the last one with the same identifier if its exit was not logged, even when the identifier was reused by another program.

Both are needed to reproduce the results of the original implementation. The tables are not in the published datasets: build them from the raw logs of CADETS_E3 or THEIA_E3 with [`add_event_details.py`](https://github.com/ubc-provenance/PIDSMaker/blob/main/dataset_preprocessing/README.md), then run:

```shell
pidsmaker captain THEIA_E3 --tuned --training.captain.event_details=True --training.captain.process_ids=True
```

## Running across families

Datasets are described by a [schema](datasets.md#adding-custom-datasets) (node types, edge types and event attributes) rather than by assumptions on a particular dataset, so a system written for one family runs on the other:

```shell
pidsmaker orthrus LANL           # a PIDS on a network dataset
pidsmaker euler CLEARSCOPE_E3    # a NIDS on a provenance dataset
```

Two differences between the families limit this:

| | On provenance datasets | On network datasets |
|---|---|---|
| **PIDSs** | All | Velox, Orthrus, Kairos, MAGIC, OCR-APT and ShadeWatcher. Flash and ThreaTrace predict node types (`predict_node_type`), which needs at least two node types, and R-Caid the executables of processes (`predict_process_tag`): network datasets only have hosts. NodLink is not tested on network datasets, and CAPTAIN needs the system calls of the DARPA TC datasets. |
| **NIDSs** | Euler and Jbeil as is. Argus, LARES, E-GraphSAGE and Anomal-E use event attributes, which provenance datasets don't have: replace them by the edge type with `--batching.edge_features=edge_type`. | All |

The combinations of this table are those run by the tests (`tests/test_network_datasets.py`). A few useful options when moving across families:

- `--construction.edge_type=logon_type` uses a categorical attribute of the events as edge type, e.g. the logon type of LANL authentications as the class predicted by Velox's `predict_edge_type`.
- `--batching.edge_features=edge_type,edge_attrs` gives the event attributes (ports, protocols, logon types...) to a PIDS encoder that reads edge features, such as Orthrus.
- Systems keep their evaluation: a PIDS on LANL is evaluated per host (`node_evaluation`, where the malicious hosts are the endpoints of malicious events), a NIDS on CLEARSCOPE_E3 per event (`edge_evaluation`, where the malicious events are those between attack nodes, with `malicious_edge_selection: both_nodes`). Switch with `evaluation.used_method`.

## Variants

`velox`
:   `orthrus` with the GNN replaced by a single linear layer (`training.encoder.used_methods: none`) and without TGN neighbor sampling (`batching.intra_graph_batching.used_methods: edges`). It is the deliberately simple system proposed in [Bilot et al.](https://tfjmp.org/publications/2025-usenixsec-2.pdf).

`pretrained_<system>`
:   The provenance systems, with node features computed by a [pretrained encoder](../features/pretrained_encoders.md) such as SPIDER: `pretrained_velox`, `pretrained_orthrus`, `pretrained_kairos`, `pretrained_magic`, `pretrained_flash`, `pretrained_nodlink` and `pretrained_threatrace`.

`cybergfm`
:   The [CyberGFM](https://arxiv.org/abs/2601.05988) baseline: BERT pretrained on random walks, then fine-tuned as a detector with link prediction.

`--tuned` on `OPTC_NET`
:   The defaults of the network configs are those of LANL. `--tuned` loads the OpTC settings of LARES (30 min windows, and its paper's two-stage evaluation with α = 5, β = 30 and the best MCC) and Argus (6 min snapshots), from `config/tuned_baselines/optc_net/`.

!!! warning "Data snooping"
    Some original configs rely on test data: for example, `kairos` featurizes nodes using all splits, test included (`featurization.training_split: all`). PIDSMaker keeps the original configs for reproducibility, except `orthrus`, which is non-snooped by default for fair comparisons: its word2vec model is trained on the training split only (`featurization.training_split: train` instead of `all`), and the k-means clustering after thresholding is disabled. The top of `config/orthrus.yml` lists the overrides that reproduce the original paper. See [Bilot et al.](https://www.usenix.org/system/files/usenixsecurity25-bilot.pdf) for a detailed analysis.

## Results and reproducibility

The default configs contain the original hyperparameters of each system. The [Leaderboard](leaderboard.md) ranks the systems after tuning them on nine datasets, and `--tuned` loads the hyperparameters it found (see [Hyperparameter tuning](../features/tuning.md#run-a-tuned-system)).
Systems trained with self-supervision are [unstable](../features/instability.md), PIDSs and NIDSs alike: always evaluate them over several runs.

!!! warning "Comparing NIDSs with published results"
    - The `max_val_loss` threshold yields almost no true positives on the network datasets: AUC and AP are the meaningful metrics.
    - On `OPTC_NET`, link prediction on validation edges is close to perfect, so label-free epoch selection picks a nearly arbitrary epoch: report results over several epochs and [runs](../features/instability.md).
    - Euler and Argus evaluate OpTC on another preprocessing and labelling (IP addresses as nodes, all the events of compromised hosts malicious), so their published OpTC results are not comparable with `OPTC_NET`.

## Adding a system

Want to add your system? Follow the [tutorial](tutorial.md) to implement it with existing and new components, then [open a pull request](../community/contributing.md).
