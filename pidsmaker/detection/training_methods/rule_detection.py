"""Rule-based detection (`training.used_method: rules`): no model is trained.

The rules of `training.rules.ruleset` run on the events of the graphs of the validation and test
days (the training days are only read by the rules on `new` events). The score of an event is the
sum of the scores of the rules it matches, 0 if it matches none. Scores are saved like the losses of
the models, at epoch 0, so every evaluation of edge-level losses runs on them.

The alerts are also saved in `alerts/{val,test}.csv`, in the folder of the training task: one line
per rule, source and destination, with the number of events and the time of the first one.
"""

import csv
import os
from time import perf_counter as timer

import numpy as np

from pidsmaker.config.pipeline import get_ruleset_text
from pidsmaker.config.rulesets import load_ruleset
from pidsmaker.config.schemas import get_schema
from pidsmaker.detection.rule_engine import Events, ExternalAddresses, RuleEngine, matches
from pidsmaker.utils.dataset_utils import get_node_to_path_and_type, get_rel2id
from pidsmaker.utils.graph_store import graph_columns, load_graph, load_graph_columns
from pidsmaker.utils.labelling import has_event_labels
from pidsmaker.utils.loss_files import write_losses
from pidsmaker.utils.utils import (
    get_all_graphs_for_dates,
    init_database_connection,
    log,
    log_tqdm,
    ns_time_to_datetime_US,
)


def find_node_sets(cfg, ruleset):
    """{node ID: names of the sets of `ruleset.nodes` it belongs to}, for the nodes of the dataset
    that are in at least one set."""
    schema = get_schema(cfg)
    external_addresses = ExternalAddresses(getattr(cfg.dataset, "local_networks", None) or [])
    node_sets = {}
    _, connect = init_database_connection(cfg)
    try:
        for node_type in schema.node_types:
            sets = [
                (name, node_set)
                for name, definitions in ruleset.nodes.items()
                for node_set in definitions
                if node_set.type == node_type.name
            ]
            if not sets:
                continue
            attributes = sorted({attr for _, node_set in sets for attr in node_set.attributes})
            columns = dict(node_type.columns)
            selected = "".join(f", {columns[attr]}" for attr in attributes)

            found = {}  # {attribute values: names}, as many nodes have the same attributes
            with connect.cursor() as cur:
                cur.execute(f"SELECT index_id{selected} FROM {node_type.table};")
                for index_id, *values in cur:
                    values = tuple(values)
                    names = found.get(values)
                    if names is None:
                        attrs = dict(zip(attributes, values))
                        names = found[values] = tuple(
                            dict.fromkeys(
                                name for name, s in sets if matches(s, attrs, external_addresses)
                            )
                        )
                    if names:
                        node_sets[int(index_id)] = names
    finally:
        connect.close()
    return node_sets


def read_events(path, attributes=(), with_labels=False):
    """`Events` of the stored graph at `path`, with these attributes ({name: kind} items)."""
    cols = load_graph_columns(path)
    if cols is None:
        cols = graph_columns(load_graph(path))
    node_ids = np.array([int(n) for n in cols.node_ids], dtype=np.int64)
    times = cols.edge_attrs.array("time", np.int64)
    order = np.argsort(times, kind="stable")

    def factorize(name):
        indices, values = cols.edge_attrs.factorize(name)
        return np.asarray(indices)[order], values

    edge_types, vocabulary = factorize("label")
    return Events(
        src=node_ids[cols.src][order],
        dst=node_ids[cols.dst][order],
        times=times[order],
        edge_types=edge_types,
        vocabulary=vocabulary,
        attributes={
            name: factorize(name)
            if kind == "categorical"
            else cols.edge_attrs.array(name, np.float64)[order]
            for name, kind in attributes
        },
        labels=cols.edge_attrs.array("y", np.int64)[order] if with_labels else None,
    )


def used_attributes(ruleset, schema):
    """(name, kind) of the attributes of events used by the rules."""
    used = {condition.attribute for rule in ruleset.rules for condition in rule.where}
    return [(attr.name, attr.kind) for attr in schema.edge_attributes if attr.name in used]


class AlertLog:
    """Alerts grouped by rule, source and destination."""

    def __init__(self, ruleset):
        self.rules = ruleset.rules
        # {(rule index, src, dst): [first time, edge type, number of events, highest score]}
        self.alerts = {}

    def add(self, alerts, events):
        for i, rule, score in alerts:
            key = (rule, int(events.src[i]), int(events.dst[i]))
            alert = self.alerts.get(key)
            if alert is None:
                edge_type = events.vocabulary[events.edge_types[i]]
                self.alerts[key] = [int(events.times[i]), edge_type, 1, score]
            else:
                alert[2] += 1
                alert[3] = max(alert[3], score)

    def log_summary(self, split):
        for i, rule in enumerate(self.rules):
            keys = [key for key in self.alerts if key[0] == i]
            events = sum(self.alerts[key][2] for key in keys)
            nodes = {node for _, s, d in keys for node in (s, d)}
            log(f"{split}  {rule.name}: {events} events, {len(nodes)} nodes")

    def save(self, path, cfg):
        node_info = get_node_to_path_and_type(cfg)

        def describe(node):
            info = node_info.get(node) or {}
            return [node, info.get("type"), info.get("cmd") or info.get("path")]

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["first_time", "rule", "score", "edge_type", "events"]
                + ["src", "src_type", "src_label", "dst", "dst_type", "dst_label"]
            )
            # By first time, then in the order of the events
            for (rule, s, d), (time, edge_type, events, score) in sorted(
                self.alerts.items(), key=lambda item: item[1][0]
            ):
                writer.writerow(
                    [ns_time_to_datetime_US(time, timezone=cfg.dataset.timezone)]
                    + [self.rules[rule].name, round(score, 4), edge_type, events]
                    + describe(s)
                    + describe(d)
                )


def run_split(cfg, ruleset, engine, split, dates):
    """Runs the rules on the graphs of a split and saves the scores of its events."""
    tag_reset = cfg.training.rules.tag_reset.strip()
    rel2id = get_rel2id(cfg)
    with_labels = has_event_labels(cfg)
    attributes = used_attributes(ruleset, get_schema(cfg))
    out_dir = os.path.join(cfg.training._edge_losses_dir, split, "model_epoch_0")
    os.makedirs(out_dir, exist_ok=True)

    alert_log = AlertLog(ruleset)
    num_events, day = 0, None
    engine.reset()
    desc = "Validation" if split == "val" else "Testing"
    for path in log_tqdm(
        get_all_graphs_for_dates(cfg.transformation._graphs_dir, dates), desc=desc
    ):
        previous_day, day = day, os.path.dirname(path)
        if tag_reset == "window" or (tag_reset == "day" and day != previous_day):
            engine.reset_tags()

        events = read_events(path, attributes, with_labels)
        if len(events) == 0:
            continue
        scores, alerts = engine.run(events)
        alert_log.add(alerts, events)
        num_events += len(events)

        columns = {
            "loss": scores,
            "srcnode": events.src,
            "dstnode": events.dst,
            "time": events.times,
            "edge_type": np.array([rel2id[name] for name in events.vocabulary])[events.edge_types],
        }
        if with_labels:
            columns["y"] = events.labels
        start, end = (
            ns_time_to_datetime_US(int(t), timezone=cfg.dataset.timezone)
            for t in (events.times[0], events.times[-1])
        )
        write_losses(out_dir, f"{start}~{end}", columns)

    alert_log.log_summary(split)
    path = os.path.join(cfg.training._task_path, "alerts", f"{split}.csv")
    alert_log.save(path, cfg)
    log(f"{split}  alerts saved in {path}")
    return num_events


def main(cfg):
    schema = get_schema(cfg)
    all_rules = load_ruleset(get_ruleset_text(cfg))
    ruleset = all_rules.applicable_to(schema)
    for rule in all_rules.rules:
        if rule not in ruleset.rules:
            log(f"Rule {rule.name} does not apply to {cfg.dataset.name} (no such events)")

    node_sets = find_node_sets(cfg, ruleset)
    for name in ruleset.nodes:
        log(f"nodes  {name}: {sum(name in names for names in node_sets.values())}")
    engine = RuleEngine(ruleset, node_sets)

    if engine.known_pairs:
        attributes = used_attributes(ruleset, schema)
        graphs = get_all_graphs_for_dates(cfg.transformation._graphs_dir, cfg.dataset.train_dates)
        for path in log_tqdm(graphs, desc="Training days"):
            engine.learn(read_events(path, attributes))

    for split, dates in [("val", cfg.dataset.val_dates), ("test", cfg.dataset.test_dates)]:
        start = timer()
        num_events = run_split(cfg, ruleset, engine, split, dates)
        log(f"{split}  {num_events} events in {timer() - start:.1f}s")
