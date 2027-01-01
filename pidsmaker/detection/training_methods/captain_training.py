"""CAPTAIN (`training.used_method: captain`), see `pidsmaker/detection/captain`.

The parameters of the rules are learned on the training days, then the rules run on the validation
and test days. The score of a node is the highest margin by which a tag was below the threshold of
one of its alarms, 0 without alarm. The rules read events that are not in the graphs, but only the
nodes of the graphs are scored, like for the other systems. Scores are saved like the losses of the
models, after the last epoch only, with one row per node and time window and the node as `srcnode`.
The validation and test days are replayed separately, each from a fresh state.

The parameters and the alarms are also saved in the folder of the training task, in
`parameters.json` and `alarms/{val,test}.csv`.
"""

import csv
import json
import os
from bisect import bisect_right
from collections import Counter
from time import perf_counter as timer
from typing import NamedTuple

import numpy as np

from pidsmaker.detection.captain.engine import ALARMS, SUBJECT_ONLY_ALARMS, replay
from pidsmaker.detection.captain.events import EventReader
from pidsmaker.detection.captain.parameters import Parameters
from pidsmaker.detection.captain.stream import EVENT_TYPES, FILE, NETFLOW, NO_NODE, PROCESS
from pidsmaker.detection.training_methods.rule_detection import read_events
from pidsmaker.utils.loss_files import write_losses
from pidsmaker.utils.utils import (
    get_all_graphs_for_dates,
    init_database_connection,
    log,
    ns_time_to_datetime_US,
)

KIND_NAMES = {PROCESS: "subject", FILE: "file", NETFLOW: "netflow"}
PARAMETERS_FILE = "parameters.json"


def train(cfg, stream):
    """Learns the parameters from the alarms raised on the benign events of `stream`."""
    args = cfg.training.captain
    parameters = Parameters()
    for epoch in range(cfg.training.num_epochs):
        start = timer()
        alarms, gradients = replay(stream, parameters, args.attenuation, args.decay, train=True)
        loss = parameters.update(
            gradients,
            stream,
            lr=cfg.training.lr,
            alpha_reg=args.alpha_reg,
            gamma_reg=args.gamma_reg,
            tau_reg=args.tau_reg,
        )
        log(f"epoch {epoch}  loss {loss:.2f}  {len(alarms)} alarms  {timer() - start:.1f}s")
    return parameters


def save_parameters(path, parameters):
    with open(path, "w") as f:
        json.dump(
            {
                "alpha": [[KIND_NAMES[k], name, v] for (k, name), v in parameters.alpha.items()],
                "lam": [[list(key), v] for key, v in parameters.lam.items()],
                "tau": [[list(key), v] for key, v in parameters.tau.items()],
            },
            f,
            indent=1,
        )


def load_parameters(path):
    with open(path) as f:
        saved = json.load(f)
    kinds = {name: kind for kind, name in KIND_NAMES.items()}
    return Parameters(
        {(kinds[kind], name): value for kind, name, value in saved["alpha"]},
        {tuple(key): value for key, value in saved["lam"]},
        {tuple(key): value for key, value in saved["tau"]},
    )


def last_epoch(cfg):
    """Folder of the only epoch that is saved. The evaluation expects the first one with
    `--from_weights`."""
    return f"model_epoch_{0 if cfg._from_weights else max(cfg.training.num_epochs - 1, 0)}"


def flagged_nodes(stream, position, alarm):
    """Nodes reported by an alarm. The victims of the attacks are not."""
    nodes = [stream.src[position]]
    if alarm not in SUBJECT_ONLY_ALARMS:
        nodes += [stream.dst[position], stream.dst2[position]]
    return [int(node) for node in nodes if node != NO_NODE]


def alarmed_nodes(stream, alarms):
    """(time, node, margin) of each node reported by each alarm."""
    return [
        (int(stream.time[position]), int(stream.node_ids[node]), margin)
        for position, alarm, margin in alarms
        for node in flagged_nodes(stream, position, alarm)
    ]


class Window(NamedTuple):
    """Nodes of a graph, with the other node and the time of one of their events."""

    start: int  # times of the first and last events of the graph
    end: int
    nodes: np.ndarray  # sorted
    others: np.ndarray
    times: np.ndarray


def read_windows(cfg, dates):
    """`Window` of each graph, in the order of time."""
    windows = []
    for path in get_all_graphs_for_dates(cfg.transformation._graphs_dir, dates):
        events = read_events(path)
        if len(events) == 0:
            continue
        nodes, index = np.unique(np.concatenate([events.src, events.dst]), return_index=True)
        event = index % len(events)
        others = np.where(index < len(events), events.dst[event], events.src[event])
        start, end = int(events.times[0]), int(events.times[-1])
        windows.append(Window(start, end, nodes, others, events.times[event]))
    return sorted(windows, key=lambda window: window.start)


def node_scores(windows, alarmed):
    """Scores of the nodes of each window, and the alarmed nodes that are in no window.

    The nodes of the graphs are those scored by all systems. As the rules also read events that are
    not in the graphs, a node can have an alarm in a window whose graph does not contain it. The
    alarm is then counted in the last window before it that contains the node, else the first one.
    """
    alarmed_ids = np.unique([node for _, node, _ in alarmed]) if alarmed else []
    windows_of = {}
    for i, window in enumerate(windows):
        for node in window.nodes[np.isin(window.nodes, alarmed_ids)].tolist():
            windows_of.setdefault(node, []).append(i)

    starts = [window.start for window in windows]
    scores = [np.zeros(len(window.nodes)) for window in windows]
    unknown = set()
    for time, node, margin in alarmed:
        if node not in windows_of:
            unknown.add(node)
            continue
        i = bisect_right(windows_of[node], bisect_right(starts, time) - 1) - 1
        i = windows_of[node][max(i, 0)]
        row = np.searchsorted(windows[i].nodes, node)
        scores[i][row] = max(scores[i][row], margin)
    return scores, unknown


def save_scores(cfg, stream, alarms, split, dates):
    out_dir = os.path.join(cfg.training._edge_losses_dir, split, last_epoch(cfg))
    os.makedirs(out_dir, exist_ok=True)
    windows = read_windows(cfg, dates)
    scores, unknown = node_scores(windows, alarmed_nodes(stream, alarms))
    if unknown:
        log(f"{split}  {len(unknown)} alarmed nodes are not scored, as they are in no graph")
    for window, window_scores in zip(windows, scores):
        start, end = (
            ns_time_to_datetime_US(t, timezone=cfg.dataset.timezone)
            for t in (window.start, window.end)
        )
        columns = {
            "loss": window_scores,
            "srcnode": window.nodes,
            "dstnode": window.others,
            "time": window.times,
        }
        write_losses(out_dir, f"{start}~{end}", columns)


def save_alarms(cfg, stream, alarms, split):
    path = os.path.join(cfg.training._task_path, "alarms", f"{split}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "alarm", "margin", "event", "src", "src_name", "dst", "dst_name"])
        for position, alarm, margin in alarms:
            src, dst = stream.src[position], stream.dst[position]
            names = stream.keys[stream.key[position]]
            time = ns_time_to_datetime_US(stream.time[position], timezone=cfg.dataset.timezone)
            event = [time, ALARMS[alarm], round(margin, 4), EVENT_TYPES[stream.type[position]]]
            target = [None, None] if dst == NO_NODE else [stream.node_ids[dst], names[2]]
            writer.writerow(event + [stream.node_ids[src], names[0]] + target)
    counts = Counter(ALARMS[alarm] for _, alarm, _ in alarms)
    log(f"{split}  {len(alarms)} alarms {dict(counts)}  saved in {path}")


def main(cfg):
    args = cfg.training.captain
    days = slice(1) if cfg._test_mode else slice(None)  # the first ones, like the graphs
    _, connect = init_database_connection(cfg)
    try:
        reader = EventReader(cfg, connect)
        if cfg._from_weights:  # saved with --save_weights, instead of training
            path = os.path.join(cfg._from_weights_path, PARAMETERS_FILE)
            parameters = load_parameters(path)
            log(f"Loaded the parameters from {path}")
        else:
            stream = reader.read(cfg.dataset.train_dates[days])
            log(f"train  {len(stream)} events, {len(stream.node_ids)} nodes")
            parameters = train(cfg, stream)
            del stream
        folders = [cfg.training._task_path]
        if cfg._save_for_viz or getattr(cfg, "_save_weights", False):
            folders.append(os.path.join(cfg.training._trained_models_dir, last_epoch(cfg)))
        for folder in folders:
            os.makedirs(folder, exist_ok=True)
            save_parameters(os.path.join(folder, PARAMETERS_FILE), parameters)

        for split, dates in [("val", cfg.dataset.val_dates), ("test", cfg.dataset.test_dates)]:
            stream = reader.read(dates[days])
            start = timer()
            alarms, _ = replay(stream, parameters, args.attenuation, args.decay)
            log(f"{split}  {len(stream)} events in {timer() - start:.1f}s")
            save_alarms(cfg, stream, alarms, split)
            save_scores(cfg, stream, alarms, split, dates)
    finally:
        connect.close()
