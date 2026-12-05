---
title: Embedding visualizer
description: Explore the node embeddings of a run in an interactive 3D web viewer.
---

# Embedding visualizer

An interactive 3D web viewer of the node embeddings of a run. It reads the artifacts that a run already produced, independently of the pipeline: generate the data of a run, then open it in the browser.
{ .lead }

![PIDSMaker web embedding viewer](../img/web_ui.png)

It shows a UMAP or t-SNE projection of the embeddings of the nodes, with:

- **Temporal playback**: points appear and fade with their time window.
- **Node inspection**: click a node for its path, type, label, anomaly score and nearest neighbors; extract its causal subgraph or its edges.
- **Two embedding spaces**: the **featurization** space and the **GNN encoder** space, with a selector of the epoch.
- **Overlays**: temporal trajectories, the attack graph, a discrimination heatmap, and the false positives.

!!! info "Provenance runs"
    The viewer colors nodes by provenance type (process, file, netflow). It is not tested on the runs of network datasets.

## 1. Save the artifacts of the run

The viewer is fastest and most complete when the run saved its per-epoch model checkpoints (for the GNN encoder space and its epoch selector) and a copy of its test graphs. They are large, so they are only saved with `--save_for_viz`:

```shell
pidsmaker SYSTEM DATASET --save_for_viz
```

Without it, the featurization space works, but the GNN encoder space is skipped with a warning, and the test graphs are recomputed when needed.

## 2. Start the viewer

Start the server where PIDSMaker is installed. The UMAP projection needs the `viz` extra (`pip install "pidsmaker[viz]"`).

```shell
python -m pidsmaker.vizgen.web.viz_server
```

Then open `http://127.0.0.1:5000`. The server lists the runs of the artifact folder: `$PIDS_ARTIFACTS_DIR` if it is set, else the default of `--artifact_dir` (see [Where files are stored](../getting-started/installation.md#paths)). The last run you viewed loads automatically; **Open Run Browser** (top of the left panel) picks another.

- **Generate the data of a run** with **Run Browser > Generate**, or from the command line: `python -m pidsmaker.vizgen.web.export SYSTEM DATASET --embeddings both`.
- **Another port**: `--port 5001` (on macOS, port 5000 is used by AirPlay Receiver).
- **From another machine**: tunnel over SSH, `ssh -N -L 5000:localhost:5000 <user>@<server>`.
- **`localhost` refused but `127.0.0.1` works**: the server listens on IPv4 only while `localhost` resolves to IPv6. Start it with `--host ::`.

The [README of the viewer](https://github.com/ubc-provenance/PIDSMaker/blob/main/pidsmaker/vizgen/web/README.md) covers the run browser, the generation options and its endpoints.
