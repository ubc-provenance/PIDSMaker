"""Rulesets of the rule-based detection (`training.used_method: rules`).

A ruleset is a yml file, in `config/rules/` or given by its path, with the sections:

- `nodes`: named sets of nodes, selected by their type and attributes;
- `edges`: named lists of edge types;
- `tags`: labels that nodes get during the detection and that follow the flow of information;
- `rules`: the events that raise an alert, from their attributes, the sets and tags of their two
  nodes, whether they are new, and how many of them happened recently.

See `docs/docs/features/rules.md` for the format. This module only reads and checks rulesets (it
is imported by the configuration, so it must not import torch): they are run by
`pidsmaker/detection/rule_engine.py`.
"""

import hashlib
import os
import re
from dataclasses import dataclass, replace

import yaml

from .schemas import SCHEMAS, all_node_types

RULES_FOLDER = "rules"  # in config/


class RulesetError(ValueError):
    pass


@dataclass(frozen=True)
class NodeSet:
    """Nodes of type `type` whose attributes all match. `patterns` are (attribute, compiled
    regex) pairs, and `external` selects the netflows with a remote IP outside of the networks of
    the monitored hosts."""

    type: str
    patterns: tuple = ()
    external: bool = False

    @property
    def attributes(self):
        return [attr for attr, _ in self.patterns] + (["remote_ip"] if self.external else [])


@dataclass(frozen=True)
class Tag:
    """`initial`: node sets with the tag from the start. `propagate`: edge types along which the
    source node gives the tag to the destination node."""

    initial: tuple = ()
    propagate: frozenset = frozenset()


@dataclass(frozen=True)
class AttributeCondition:
    """Condition on an attribute of events: one of `values` and none of `excluded` for categorical
    attributes, a comparison (`operator`, `number`) for numeric ones."""

    attribute: str
    values: frozenset = frozenset()
    excluded: frozenset = frozenset()
    operator: str = None
    number: float = None


@dataclass(frozen=True)
class Count:
    """At least `at_least` events (or distinct nodes `distinct`) of the same nodes `by` within
    `minutes`."""

    by: tuple
    minutes: float
    at_least: int
    distinct: str = None


@dataclass(frozen=True)
class Condition:
    """Names of node sets and tags that a node must have (`required`) and not have (`excluded`)."""

    required: tuple = ()
    excluded: tuple = ()


@dataclass(frozen=True)
class Rule:
    name: str
    edges: frozenset
    src: Condition
    dst: Condition
    where: tuple = ()  # of AttributeCondition
    new: bool = False
    count: Count = None
    score: float = 1.0
    tag_src: tuple = ()
    tag_dst: tuple = ()
    description: str = ""


@dataclass(frozen=True)
class Ruleset:
    nodes: dict  # {name: list of NodeSet}: a node is in the set when any of them matches
    tags: dict  # {name: Tag}
    rules: tuple  # of Rule

    @property
    def edge_types(self):
        """Edge types used by the rules."""
        return frozenset().union(*(rule.edges for rule in self.rules))

    def applicable_to(self, schema):
        """The ruleset with only the rules that can match events of a dataset of this schema: those
        with some of their edge types and all the attributes of their events."""
        attributes = {attr.name for attr in schema.edge_attributes}
        rules = tuple(
            rule
            for rule in self.rules
            if rule.edges & set(schema.rel2id)
            and all(c.attribute in attributes for c in rule.where)
        )
        return replace(self, rules=rules)


def get_ruleset_file(name, config_root):
    """Path of a ruleset: `name` is a ruleset of `config/rules/` or the path of a yml file."""
    if name is None:
        raise RulesetError("Missing `training.rules.ruleset`.")
    name = str(name).strip()
    if name.endswith((".yml", ".yaml")):
        path = os.path.abspath(os.path.expanduser(name))
        if not os.path.isfile(path):
            raise RulesetError(f"Ruleset file not found: {path}")
        return path
    folder = os.path.join(config_root, RULES_FOLDER)
    path = os.path.join(folder, f"{name}.yml")
    if not os.path.isfile(path):
        available = sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".yml"))
        raise RulesetError(
            f"Unknown ruleset `{name}`. Use one of {available} or the path of a yml file."
        )
    return path


def _load_yaml(text):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RulesetError(f"the file is not valid YAML: {e}") from None


def ruleset_hash(text):
    """Hash of the content of a ruleset file, part of the hash of the training task: editing the
    rules runs the detection again. Comments and layout have no effect."""
    return hashlib.sha256(repr(_load_yaml(text)).encode("utf-8")).hexdigest()


def load_ruleset(text):
    """Reads and checks the content of a ruleset file."""
    try:
        return parse_ruleset(_load_yaml(text))
    except RulesetError as e:
        raise RulesetError(f"Invalid ruleset: {e}") from None


NUMERIC_CONDITION = re.compile(r"\s*(>=|<=|>|<)\s*(-?[0-9.]+(?:e[0-9]+)?)\s*", re.IGNORECASE)


def _parse_attribute_condition(attribute, value, where):
    """Condition on the event attribute `attribute`, from its value in the `where` of a rule."""
    definitions = [
        attr
        for schema in SCHEMAS.values()
        for attr in schema.edge_attributes
        if attr.name == attribute
    ]
    if not definitions:
        known = sorted({attr.name for s in SCHEMAS.values() for attr in s.edge_attributes})
        raise RulesetError(f"{where}: unknown attribute `{attribute}`, expected one of {known}")

    if definitions[0].kind == "numeric":
        match = NUMERIC_CONDITION.fullmatch(str(value))
        if not match:
            raise RulesetError(f"{where}: `{attribute}` needs a comparison (e.g. `>= 100`)")
        return AttributeCondition(attribute, operator=match.group(1), number=float(match.group(2)))

    known = {str(v) for attr in definitions for v in attr.values}
    values, excluded = set(), set()
    for name in _names(str(value), where):  # e.g. a port, read as an integer
        target = values
        if name.startswith("not "):
            name, target = name[4:].strip(), excluded
        if name not in known:
            raise RulesetError(f"{where}: unknown `{attribute}` `{name}`, expected {sorted(known)}")
        target.add(name)
    if not values and not excluded:
        raise RulesetError(f"{where}: `{attribute}` is empty")
    return AttributeCondition(attribute, frozenset(values), frozenset(excluded))


def _parse_count(value, where):
    if value is None:
        return None
    _check_keys(value, ["by", "distinct", "minutes", "at_least"], where)
    by = tuple(_names(value.get("by"), f"`by` of {where}"))
    if not by or not set(by) <= {"src", "dst"}:
        raise RulesetError(f"`by` of {where} should be `src`, `dst` or `src, dst`, found {by}")
    distinct = value.get("distinct")
    if distinct not in (None, "src", "dst") or distinct in by:
        raise RulesetError(f"`distinct` of {where} should be `src` or `dst`, and not in `by`")
    minutes, at_least = value.get("minutes"), value.get("at_least")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or minutes <= 0:
        raise RulesetError(f"`minutes` of {where} should be a number > 0, found {minutes!r}")
    if isinstance(at_least, bool) or not isinstance(at_least, int) or at_least < 1:
        raise RulesetError(f"`at_least` of {where} should be an integer >= 1, found {at_least!r}")
    return Count(by, float(minutes), at_least, distinct)


def _names(value, where):
    """Names of a comma-separated string."""
    if value is None:
        return []
    if not isinstance(value, str):
        raise RulesetError(f"{where} should be a comma-separated list of names, found {value!r}")
    return [name.strip() for name in value.split(",") if name.strip()]


def _section(content, name, where="the ruleset"):
    section = content.get(name)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise RulesetError(f"`{name}` of {where} should map names to their definition")
    return section


def _check_keys(definition, allowed, where):
    if not isinstance(definition, dict):
        raise RulesetError(f"{where} should be a mapping, found {definition!r}")
    unknown = sorted(str(key) for key in set(definition) - set(allowed))
    if unknown:
        raise RulesetError(f"{where} has unknown keys {unknown}, expected {sorted(allowed)}")


def _parse_node_set(definition, where):
    """List of `NodeSet` (a list of definitions selects the nodes matching any of them)."""
    if isinstance(definition, list):
        if not definition:
            raise RulesetError(f"{where} is empty")
        return [node_set for d in definition for node_set in _parse_node_set(d, where)]

    node_types = {name: nt.attributes for name, nt in all_node_types().items()}
    node_type = definition.get("type") if isinstance(definition, dict) else None
    if node_type not in node_types:
        raise RulesetError(
            f"{where} needs a `type` among {sorted(node_types)}, found {node_type!r}"
        )
    attributes = node_types[node_type]
    can_be_external = "remote_ip" in attributes
    _check_keys(
        definition, ["type", *attributes] + (["external"] if can_be_external else []), where
    )

    external = definition.get("external", False)
    if not isinstance(external, bool):
        raise RulesetError(f"`external` of {where} should be a boolean")
    patterns = []
    for attr in attributes:
        if attr not in definition:
            continue
        try:
            patterns.append((attr, re.compile(str(definition[attr]))))
        except re.error as e:
            raise RulesetError(f"`{attr}` of {where} is not a valid regex: {e}") from None
    return [NodeSet(node_type, tuple(patterns), external)]


def parse_ruleset(content):
    """Checks the content of a ruleset file. Returns a `Ruleset`."""
    if not isinstance(content, dict):
        raise RulesetError("the file is empty")
    _check_keys(content, ["description", "nodes", "edges", "tags", "rules"], "the ruleset")

    all_edge_types = {
        name
        for schema in SCHEMAS.values()
        for name in [
            *schema.rel2id,
            *(v for a in schema.edge_attributes if a.kind == "categorical" for v in a.values),
        ]
        if isinstance(name, str)
    }
    edge_groups = {}
    for name, types in _section(content, "edges").items():
        types = _names(types, f"edges `{name}`")
        unknown = [t for t in types if t not in all_edge_types]
        if unknown or not types:
            raise RulesetError(f"edges `{name}` has unknown edge types {unknown}")
        if name in all_edge_types:
            raise RulesetError(f"edges `{name}` has the name of an edge type")
        edge_groups[name] = types

    def parse_edges(value, where):
        edge_types = set()
        for name in _names(value, where):
            if name not in edge_groups and name not in all_edge_types:
                raise RulesetError(f"{where}: `{name}` is neither an edge type nor in `edges`")
            edge_types.update(edge_groups.get(name, [name]))
        return frozenset(edge_types)

    nodes = {
        name: _parse_node_set(definition, f"nodes `{name}`")
        for name, definition in _section(content, "nodes").items()
    }

    tags = {}
    for name, definition in _section(content, "tags").items():
        where = f"tag `{name}`"
        definition = definition or {}
        _check_keys(definition, ["initial", "propagate"], where)
        if name in nodes:
            raise RulesetError(f"`{name}` is both a tag and a set of `nodes`")
        initial = _names(definition.get("initial"), f"`initial` of {where}")
        unknown = [n for n in initial if n not in nodes]
        if unknown:
            raise RulesetError(f"`initial` of {where}: {unknown} not in `nodes`")
        propagate = parse_edges(definition.get("propagate"), f"`propagate` of {where}")
        tags[name] = Tag(tuple(initial), propagate)

    def parse_condition(value, where):
        required, excluded = [], []
        for name in _names(value, where):
            target = required
            if name.startswith("not "):
                name, target = name[4:].strip(), excluded
            if name not in nodes and name not in tags:
                raise RulesetError(f"{where}: `{name}` is neither in `nodes` nor in `tags`")
            target.append(name)
        return Condition(tuple(required), tuple(excluded))

    def parse_tags(value, where):
        names = _names(value, where)
        unknown = [n for n in names if n not in tags]
        if unknown:
            raise RulesetError(f"{where}: {unknown} not in `tags`")
        return tuple(names)

    rules = []
    for name, definition in _section(content, "rules").items():
        where = f"rule `{name}`"
        _check_keys(
            definition,
            ["description", "edges", "where", "src", "dst", "new", "count"]
            + ["score", "tag_src", "tag_dst"],
            where,
        )
        edges = parse_edges(definition.get("edges"), f"`edges` of {where}")
        if not edges:
            raise RulesetError(f"{where} has no `edges`")
        score = definition.get("score", 1.0)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score < 0:
            raise RulesetError(f"`score` of {where} should be a number >= 0, found {score!r}")
        attributes = definition.get("where") or {}
        if not isinstance(attributes, dict):
            raise RulesetError(f"`where` of {where} should map event attributes to their values")
        new = definition.get("new", False)
        if not isinstance(new, bool):
            raise RulesetError(f"`new` of {where} should be a boolean")
        rules.append(
            Rule(
                name=str(name),
                edges=edges,
                src=parse_condition(definition.get("src"), f"`src` of {where}"),
                dst=parse_condition(definition.get("dst"), f"`dst` of {where}"),
                where=tuple(
                    _parse_attribute_condition(attr, value, f"`where` of {where}")
                    for attr, value in attributes.items()
                ),
                new=new,
                count=_parse_count(definition.get("count"), f"`count` of {where}"),
                score=float(score),
                tag_src=parse_tags(definition.get("tag_src"), f"`tag_src` of {where}"),
                tag_dst=parse_tags(definition.get("tag_dst"), f"`tag_dst` of {where}"),
                description=str(definition.get("description") or "").strip(),
            )
        )
    if not rules:
        raise RulesetError("no `rules`")
    if not any(rule.score > 0 for rule in rules):
        raise RulesetError("all the rules have a score of 0: nothing can be detected")

    return Ruleset(nodes=nodes, tags=tags, rules=tuple(rules))
