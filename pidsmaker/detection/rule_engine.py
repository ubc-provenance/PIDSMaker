"""Engine of the rule-based detection (see `pidsmaker/config/rulesets.py` for the rulesets).

Events are read once, in time order. Each node has a bit mask: one bit per set of `nodes` it
belongs to, which never changes, and one bit per tag it currently has. What an event does only
depends on its class (its type, and the rules whose conditions on events it satisfies) and on the
masks of its two nodes, so it is computed once per combination and cached: the cost per event does
not depend on the number of rules. Only the counts of events are computed for each event.
"""

import ipaddress
import operator
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from pidsmaker.config.schemas import NULL_VALUES


class ExternalAddresses:
    """Whether an IP address is outside of the monitored networks: neither in `local_networks`
    nor private, loopback, link-local, multicast, unspecified or reserved. Values that are not IP
    addresses are not external."""

    def __init__(self, local_networks=()):
        self.local_networks = [ipaddress.ip_network(n) for n in local_networks]

    def __contains__(self, value):
        try:
            ip = ipaddress.ip_address(str(value).strip())
        except ValueError:
            return False
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        # `is_global` excludes private, loopback, link-local, unspecified and broadcast addresses
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            return False
        return not any(ip in network for network in self.local_networks)


def matches(node_set, attrs, external_addresses):
    """Whether a node with the attributes `attrs` (dict) is in `node_set` (a `NodeSet`)."""
    for attr, pattern in node_set.patterns:
        value = attrs[attr]
        if value is None or str(value) in NULL_VALUES or not pattern.search(str(value)):
            return False
    return not node_set.external or attrs["remote_ip"] in external_addresses


@dataclass
class Events:
    """Events sorted by time.

    `edge_types` are indices in `vocabulary`, the names of the edge types. `attributes` maps the
    attributes used by the rules to (indices, values) for categorical attributes, and to an array
    for numeric ones. `labels` are the labels of the events, if the dataset has any."""

    src: np.ndarray
    dst: np.ndarray
    times: np.ndarray
    edge_types: np.ndarray
    vocabulary: list
    attributes: dict = field(default_factory=dict)
    labels: np.ndarray = None

    def __len__(self):
        return len(self.src)


OPERATORS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt}


def attribute_matches(condition, events):
    """(E,) boolean array: the events that satisfy an `AttributeCondition`."""
    values = events.attributes[condition.attribute]
    if condition.operator is not None:
        return OPERATORS[condition.operator](values, condition.number)  # False for NaN
    indices, names = values
    allowed = [
        (not condition.values or name in condition.values) and name not in condition.excluded
        for name in names
    ]
    return np.array(allowed, dtype=bool)[indices]


class KnownPairs:
    """Pairs of nodes (source, destination) seen during the training days."""

    def __init__(self):
        self._known = np.empty(0, dtype=np.int64)
        self._added = []

    @staticmethod
    def _codes(src, dst):
        return (src.astype(np.int64) << 32) | dst.astype(np.int64)

    def add(self, src, dst):
        self._added.append(np.unique(self._codes(src, dst)))

    def contains(self, src, dst):
        if self._added:
            self._known = np.unique(np.concatenate([self._known, *self._added]))
            self._added = []
        return np.isin(self._codes(src, dst), self._known)


class SlidingCount:
    """Number of events, or of distinct nodes, of the last minutes (see `rulesets.Count`)."""

    def __init__(self, count):
        self.count = count
        self.duration = int(count.minutes * 60_000_000_000)
        # {nodes of `by`: (events of the last minutes, occurrences of each value)}
        self.windows = {}

    def add(self, src, dst, time):
        """Adds an event and returns the count of its nodes."""
        nodes = {"src": src, "dst": dst}
        key = tuple(nodes[name] for name in self.count.by)
        events, values = self.windows.setdefault(key, (deque(), Counter()))
        value = nodes.get(self.count.distinct)
        events.append((time, value))
        values[value] += 1
        while events[0][0] <= time - self.duration:
            _, old = events.popleft()
            values[old] -= 1
            if not values[old]:
                del values[old]
        return len(values) if self.count.distinct else len(events)


class RuleEngine:
    """Runs a ruleset on events.

    Args:
        ruleset: `Ruleset`
        node_sets: {node ID: names of the sets of `ruleset.nodes` it belongs to}, where nodes
            that are in no set can be absent
    """

    def __init__(self, ruleset, node_sets):
        self.ruleset = ruleset
        self.bits = {name: 1 << i for i, name in enumerate([*ruleset.nodes, *ruleset.tags])}

        initial_tags = {name: 0 for name in ruleset.nodes}
        for tag_name, tag in ruleset.tags.items():
            for set_name in tag.initial:
                initial_tags[set_name] |= self.bits[tag_name]
        masks = {}  # {names: mask}, as many nodes are in the same sets
        self.initial_masks = {}
        for node, names in node_sets.items():
            names = tuple(names)
            if names not in masks:
                mask = 0
                for name in names:
                    mask |= self.bits[name] | initial_tags[name]
                masks[names] = mask
            self.initial_masks[node] = masks[names]

        # Rules with conditions on the events themselves
        self.conditional = [i for i, r in enumerate(ruleset.rules) if r.where or r.new]
        self.known_pairs = {i: KnownPairs() for i, r in enumerate(ruleset.rules) if r.new}
        self._transitions = {}  # {class of events: {(source mask, destination mask): effect}}
        self.reset()

    def reset(self):
        """Forgets the events, but not those of the training days."""
        self.reset_tags()
        self.counts = {
            i: SlidingCount(rule.count) for i, rule in enumerate(self.ruleset.rules) if rule.count
        }

    def reset_tags(self):
        """Removes the tags that nodes got from the events."""
        self.masks = dict(self.initial_masks)

    def learn(self, events):
        """Adds events of the training days, which are then not `new`."""
        for i, known in self.known_pairs.items():
            rule = self.ruleset.rules[i]
            same = np.isin(events.edge_types, self._type_indices(rule, events))
            same &= self._where(rule, events)
            known.add(events.src[same], events.dst[same])

    @staticmethod
    def _type_indices(rule, events):
        return [i for i, name in enumerate(events.vocabulary) if name in rule.edges]

    @staticmethod
    def _where(rule, events):
        holds = np.ones(len(events), dtype=bool)
        for condition in rule.where:
            holds &= attribute_matches(condition, events)
        return holds

    def _event_classes(self, events):
        """Classes of the events: (indices, [(edge type, rules whose event conditions hold)])."""
        indices = events.edge_types.astype(np.int64)
        classes = [(name, frozenset()) for name in events.vocabulary]
        for i in self.conditional:
            rule = self.ruleset.rules[i]
            if not self._type_indices(rule, events):
                continue
            holds = self._where(rule, events)
            if rule.new:
                holds &= ~self.known_pairs[i].contains(events.src, events.dst)
            indices = indices + len(classes) * holds
            classes = classes + [(name, rules | {i}) for name, rules in classes]
            # Only keeps the classes that have events
            present = np.flatnonzero(np.bincount(indices, minlength=len(classes)))
            position = np.zeros(len(classes), dtype=np.int64)
            position[present] = np.arange(len(present))
            indices, classes = position[indices], [classes[p] for p in present]
        return indices, classes

    def _event_rules(self, event_class):
        """Indices of the rules that events of this class can match."""
        edge_type, satisfied = event_class
        return [
            i
            for i, rule in enumerate(self.ruleset.rules)
            if edge_type in rule.edges and (i not in self.conditional or i in satisfied)
        ]

    def _mask(self, names):
        mask = 0
        for name in names:
            mask |= self.bits[name]
        return mask

    def _effect(self, event_class, src_mask, dst_mask):
        """Effect of an event: (bits added to the source, bits added to the destination, indices of
        the rules that match, indices of those that match if their count is reached), or None if it
        does nothing.

        Rules see the tags that the nodes had before the event."""
        add_src = add_dst = 0
        matched, counted = [], []
        for i in self._event_rules(event_class):
            rule = self.ruleset.rules[i]
            if any(
                mask & self._mask(condition.required) != self._mask(condition.required)
                or mask & self._mask(condition.excluded)
                for mask, condition in ((src_mask, rule.src), (dst_mask, rule.dst))
            ):
                continue
            if rule.count:
                counted.append(i)
                continue
            add_src |= self._mask(rule.tag_src)
            add_dst |= self._mask(rule.tag_dst)
            matched.append(i)
        for name, tag in self.ruleset.tags.items():
            if event_class[0] in tag.propagate and src_mask & self.bits[name]:
                add_dst |= self.bits[name]
        add_src &= ~src_mask
        add_dst &= ~dst_mask
        if not (add_src or add_dst or matched or counted):
            return None
        return add_src, add_dst, tuple(matched), tuple(counted)

    def run(self, events):
        """Runs the rules on `events`.

        Returns:
            scores: (E,) array, sum of the scores of the rules matched by each event
            alerts: list of (event index, rule index, score)
        """
        scores = np.zeros(len(events), dtype=np.float64)
        alerts = []
        if len(events) == 0:
            return scores, alerts
        rules = self.ruleset.rules
        rule_scores = [rule.score for rule in rules]

        # Only the classes used by a rule or a tag can have an effect
        indices, classes = self._event_classes(events)
        propagating = frozenset().union(*(tag.propagate for tag in self.ruleset.tags.values()))
        is_used = np.array([c[0] in propagating or bool(self._event_rules(c)) for c in classes])
        used = np.flatnonzero(is_used[indices])
        transitions = [self._transitions.setdefault(c, {}) for c in classes]

        masks = self.masks
        get_mask = masks.get
        missing = object()
        for i, s, d, c in zip(
            used.tolist(),
            events.src[used].tolist(),
            events.dst[used].tolist(),
            indices[used].tolist(),
        ):
            key = (get_mask(s, 0), get_mask(d, 0))
            effect = transitions[c].get(key, missing)
            if effect is missing:
                effect = transitions[c][key] = self._effect(classes[c], *key)
            if effect is None:
                continue
            add_src, add_dst, matched, counted = effect
            for r in matched:
                alerts.append((i, r, rule_scores[r]))
                scores[i] += rule_scores[r]
            for r in counted:
                count, rule = self.counts[r].add(s, d, int(events.times[i])), rules[r]
                if count >= rule.count.at_least:
                    # Larger bursts are more suspicious
                    score = rule.score * count / rule.count.at_least
                    alerts.append((i, r, score))
                    scores[i] += score
                    add_src |= self._mask(rule.tag_src)
                    add_dst |= self._mask(rule.tag_dst)
            if add_src:
                masks[s] = get_mask(s, 0) | add_src
            if add_dst:
                masks[d] = get_mask(d, 0) | add_dst
        return scores, alerts
