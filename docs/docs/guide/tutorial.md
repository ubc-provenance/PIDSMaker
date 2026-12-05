---
title: "Tutorial: a new system"
description: Build a new detector from existing PIDSMaker components and a custom GraphSAGE-based encoder, run it on provenance and network datasets and analyze its results.
---

# Tutorial: build a new system

We build a new system from existing components and a new encoder, evaluate it on node-level detection in a provenance dataset, then run it on a network dataset.
{ .lead }

## Architecture

The new system:

- embeds the textual attributes of entities (file paths, command lines, IP addresses) with word2vec;
- projects source and destination nodes separately, to learn behavior-specific representations;
- captures the structure of the provenance graph with GraphSAGE layers;
- is trained, like Kairos and Orthrus, to predict the type of each edge with a two-layer MLP decoder;
- flags as malicious the nodes whose score exceeds the maximum loss seen on the validation set.

![Architecture](../img/archi.jpg)

We implement the encoder and register it so that the config can select it, then write the YAML config of the system and run it.

!!! info "Requirements"
    - A GPU with at least 5 GB of memory, or a CPU
    - More than 20 GB of RAM and 10 GB of storage
    - PIDSMaker [installed from source](../getting-started/installation.md#1-install-pidsmaker) (`pip install -e .`), since we add files to its code and configs

## 1. Write the encoder

The encoder projects source and destination nodes with two linear layers, sums them per node, and passes the result to a GraphSAGE model:

``` py title="pidsmaker/encoders/custom_encoder.py"
import torch.nn as nn

from pidsmaker.encoders import SAGE


class CustomEncoder(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, graph_reindexer, activation, dropout, num_layers, device):
        super().__init__()

        self.src_proj = nn.Linear(in_dim, hid_dim)
        self.dst_proj = nn.Linear(in_dim, hid_dim)

        self.sage = SAGE(
            in_dim=hid_dim,
            hid_dim=hid_dim,
            out_dim=out_dim,
            activation=activation,
            dropout=dropout,
            num_layers=num_layers,
        )

        self.graph_reindexer = graph_reindexer

    def forward(self, x_src, x_dst, edge_index, **kwargs):
        # Project source and destination nodes in separate embedding spaces
        h_src = self.src_proj(x_src)  # (E, d)
        h_dst = self.dst_proj(x_dst)  # (E, d)

        # Reshape features to (N, d)
        h_src_N, h_dst_N = self.graph_reindexer.node_features_reshape(edge_index, h_src, h_dst, x_is_tuple=True)
        h = h_src_N + h_dst_N  # (N, d)

        # Pass them through a SAGE GNN, which returns {"h": node embeddings}
        return self.sage(h, edge_index)
```

Export it from the package of encoders:

``` py title="pidsmaker/encoders/__init__.py"
...
from .custom_encoder import CustomEncoder
```

## 2. Register it

Two arguments are specific to this encoder: the `activation` function and the number of GNN layers, `num_layers`. Declare them, so that they can be set in the config and on the command line:

``` py title="pidsmaker/config/config.py"
ENCODERS_CFG = {
    ...
    "custom_encoder": {
        "activation": Arg(str),
        "num_layers": Arg(int),
    },
}
```

!!! note
    Every encoder must be declared in `ENCODERS_CFG`, even without arguments (`"custom_encoder": {}`).

Encoders are built in `encoder_block_factory()`, in `pidsmaker/factory.py`. Our encoder needs the `graph_reindexer` of the model: add it to the arguments of `encoder_block_factory()` and pass it in the call of `encoder_factory()`. Then add a case for the encoder, whose name is the one used in the config:

``` py title="pidsmaker/factory.py: encoder_block_factory()"
    ...
    elif method == "custom_encoder":
        encoder = CustomEncoder(
            in_dim=in_dim,
            hid_dim=node_hid_dim,
            out_dim=node_out_dim,
            dropout=dropout,
            graph_reindexer=graph_reindexer,
            activation=activation_fn_factory(cfg.training.encoder.custom_encoder.activation),
            num_layers=cfg.training.encoder.custom_encoder.num_layers,
            device=device,
        )
```

The arguments of the encoder are read from `cfg.training.encoder.custom_encoder`.

## 3. Write the config

The config describes the whole pipeline of the system. Ours starts from `orthrus` and overrides what changes. All the arguments are listed in the [Reference](../reference/tasks.md).

``` yaml title="config/custom_system.yml"
_include_yml: orthrus # (1)!

construction:
  time_window_size: 15.0 # (2)!
  node_label_features: # (3)!
    subject: type, path, cmd_line
    file: type, path
    netflow: type, remote_ip, remote_port

featurization:
  emb_dim: 128
  epochs: 50
  used_method: word2vec # (4)!
  word2vec:
    alpha: 0.025
    window_size: 5
    min_count: 1
    use_skip_gram: True
    num_workers: 1
    compute_loss: True
    negative: 5
    decline_rate: 30

batching:
  node_features: node_emb,node_type # (5)!
  edge_features: none # (6)!
  intra_graph_batching:
    used_methods: none # (7)!

training:
  lr: 0.0001
  node_hid_dim: 128
  node_out_dim: 128

  encoder:
    dropout: 0.3
    used_methods: custom_encoder # (8)!
    custom_encoder:
      activation: relu
      num_layers: 3

  decoder:
    used_methods: predict_edge_type # (9)!
    predict_edge_type:
      decoder: edge_mlp # (10)!
      edge_mlp:
        src_dst_projection_coef: 2 # (11)!
        architecture_str: linear(0.5) | relu # (12)!

evaluation:
  used_method: node_evaluation # (13)!
  node_evaluation:
    threshold_method: max_val_loss # (14)!
    use_kmeans: False # (15)!
```

1.  Inherits all the arguments of `config/orthrus.yml`.
2.  Graphs of 15-minute time windows.
3.  The attributes in the label of each type of entity.
4.  A word2vec model embeds the label of each node (`node_label_features`) into a vector of size `emb_dim`.
5.  The node features given to the encoder: the word2vec embedding, concatenated with the one-hot type of the entity.
6.  The encoder uses no edge features.
7.  `orthrus` splits each time window into batches of 1024 edges and adds the last neighbors of the TGN; `none` keeps one graph per window, as our encoder does not use the TGN.
8.  Our new encoder, with its two arguments below.
9.  The objective: predict the type of each edge.
10. `edge_mlp` is an MLP for edge-level tasks: it projects source and destination nodes with separate linear layers, then applies the layers of `architecture_str`.
11. The output of these projections is twice the size of their input.
12. A two-layer MLP with a ReLU activation: a last linear layer is added to match the size expected by the objective, here the number of edge types.
13. Node-level detection.
14. The threshold is the maximum loss on the validation set.
15. Plain thresholding, without clustering.

## 4. Run it

With the editable install, your changes to the code are used without reinstalling:

``` sh
pidsmaker custom_system CADETS_E3 --project=test_custom_system
```

For real experiments, run it in the background and follow its logs, figures and metrics in Weights & Biases (after `wandb login`):

``` sh
pidsmaker custom_system CADETS_E3 --wandb --background --project=test_custom_system
```

Add `--cpu` to run on CPU.

## 5. Analyze the results

In the `test_custom_system` project of W&B, logs and metrics are updated as the run progresses.

![Logs](../img/logs.jpg)

At the end of the run, figures show how well the model separates attack nodes from benign ones:

![Red dots](../img/red-dots.jpg)

The scores separate benign nodes from some of the malicious nodes of the three attacks of CADETS_E3. However, the threshold (vertical line) is poorly placed: it gives 21 TPs and 33 FPs, whereas some attack nodes could be detected without any FP.

W&B also records the GPU memory, RAM and CPU usage of the run:

![Metrics](../img/metrics.jpg)

## 6. Try variants

These arguments are not necessarily the best ones for this dataset. Variants are easy to try from the command line, and several runs fit on one GPU (usually 3 to 4 runs of simple architectures on an A100):

``` sh
# Only the word2vec embedding as node features, without the node type
pidsmaker custom_system CADETS_E3 --wandb --background --project=test_custom_system \
    --batching.node_features=node_emb

# Larger embeddings
pidsmaker custom_system CADETS_E3 --wandb --background --project=test_custom_system \
    --training.node_hid_dim=256 \
    --training.node_out_dim=256

# Fewer GNN layers
pidsmaker custom_system CADETS_E3 --wandb --background --project=test_custom_system \
    --training.encoder.custom_encoder.num_layers=2
```

For a systematic search, see [Hyperparameter tuning](../features/tuning.md), and measure the variance of each config over several seeds ([Instability](../features/instability.md)).

## 7. Run it on network data

Nothing in our system is specific to provenance: the encoder only sees node features and edges, and the objective predicts edge types. The same config runs on a [network dataset](datasets.md#network-datasets), whose nodes are hosts and edges authentications:

``` sh
pidsmaker custom_system LANL --wandb --background --project=test_custom_system \
    --construction.edge_type=logon_type
```

The decoder now predicts the logon type of each authentication (`Network`, `Interactive`, `RemoteInteractive`...) instead of a system call, and `node_evaluation` scores hosts, whose ground truth is the endpoints of the red team's authentications. To evaluate each authentication instead, as the network systems do, add `--evaluation.used_method=edge_evaluation`.

Host names carry little information for word2vec, unlike file paths and command lines: network systems learn the identity of each host instead, and use the attributes of events. See how they are built in [Systems](systems.md#components-at-a-glance), and the differences between both kinds of data at each stage in [Pipeline](pipeline.md#provenance-and-network-views).
