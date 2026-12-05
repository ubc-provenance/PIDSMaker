---
title: Batching & sampling
description: Global, intra-graph and inter-graph batching strategies, and TGN last-neighbor sampling.
---

# Batching & sampling

Batching groups the edges, nodes or graphs given to the model at each step. By default, each time-window graph built by [construction](../guide/pipeline.md#the-stages) is one batch; three strategies change this, in the `batching` section of the config.
{ .lead }

![Batching](../img/batching.jpg)

The three strategies apply one after the other, and can be combined:

| Strategy | Argument | What it does |
|---|---|---|
| Global | `global_batching.used_method`: `edges`, `minutes`, `unique_edge_types` or `none` | Flattens all the graphs into one temporal graph and cuts it again: into graphs of `global_batching_batch_size` edges (`edges`) or minutes (`minutes`), or so that the edges between two nodes have distinct types (`unique_edge_types`). |
| Intra-graph | `intra_graph_batching.used_methods`: `edges`, `tgn_last_neighbor` or `none` | Splits each graph into smaller graphs of `edges.intra_graph_batch_size` edges (e.g. 1024 in Orthrus), and builds the [TGN neighbor graphs](#tgn-last-neighbor-sampling). |
| Inter-graph | `inter_graph_batching.used_method`: `graph_batching` or `none` | Stacks `inter_graph_batch_size` graphs into one batch, without overlap, as the [mini-batching of PyG](https://pytorch-geometric.readthedocs.io/en/latest/advanced/batching.html). Not supported with the TGN. |

All the arguments are in the [batching reference](../reference/tasks.md#stage-4-batching).

## Choosing the batch size

The batch size trades memory, speed and what the model can learn:

- **Larger batches** train faster and span longer periods, but use more GPU memory and can give nodes many neighbors, whose information is then squashed into one embedding.
- **Smaller batches** use less GPU memory and aggregate finer neighborhoods, but train more slowly and can miss patterns that span longer periods.

## TGN last-neighbor sampling

The [Temporal Graph Network (TGN)](https://arxiv.org/abs/2006.10637) embeds the nodes of a batch at time *t* from their last neighbors in the batches before *t*. `tgn_last_neighbor` in `intra_graph_batching.used_methods` precomputes these neighbors for every graph: it adds `tgn_*` attributes to the graph, read by the encoder, without replacing it. `tgn_neighbor_size` sets the number of last neighbors kept per node.

Add `tgn` to `training.encoder.used_methods` to use them: the TGN wraps the other encoder, which is applied to the neighbor graph. Kairos and Orthrus (provenance) and Jbeil (network) use it, e.g. `used_methods: tgn,graph_attention`.

With `tgn_last_neighbor.negative_destinations`, a negative destination is drawn for each edge, uniformly among the destinations of the training graphs (or of all graphs, for validation and test), and embedded by the TGN with the nodes of the batch, as in TGN and Jbeil. The `tgn` negative sampling of `predict_edge_contrastive` uses them (see `config/jbeil.yml`).
