"""Benchmark specs: which systems to run on which datasets, with which args, and how to search
their hyperparameters (see config/benchmark/*.yml and the "Run a benchmark" page of the docs).

    datasets: [CADETS_E3, THEIA_E3]
    search:                      # coordinate search, one stage per key, in this order
      training.lr: [1, 0.1, 10]  # factors of the default value of the system
      training.node_hid_dim: [0.5, 2]
    follow:                      # set to the value of another key when equal to it by default
      training.node_out_dim: training.node_hid_dim
    metric: adp_score            # selects the best config (ties: tiebreak, then the default)
    tiebreak: discrimination
    run_n_times: 1               # > 1: each config runs N times (seeds), ranked by <metric>_mean
    systems:
      velox: {}
      argus:
        args: [--batching.edge_features=edge_type]
      my_velox:                  # any id; `model` is the system it runs
        model: velox
        name: Velox (my variant)
        args: [--training.num_epochs=20]
        dataset_args:
          THEIA_E3: [--training.lr=0.001]
        search: none             # only its default config (or a search of its own)
"""

import copy
import json
import os
import re

import yaml

from pidsmaker.config.pipeline import ROOT_PROJECT_PATH

SPEC_DIR = os.path.join(ROOT_PROJECT_PATH, "config", "benchmark")
DEFAULTS = {
    "search": {"training.lr": [1, 0.1, 10], "training.node_hid_dim": [0.5, 2]},
    "follow": {"training.node_out_dim": "training.node_hid_dim"},
    "metric": "adp_score",
    "tiebreak": "discrimination",
    "run_n_times": 1,
    "timeout_h": None,
    # JSON file {job id: estimated hours} (relative to the spec) to balance the shards
    "costs": None,
    # Version of the leaderboard of the spec (1, 2, ...): its page data, Hugging Face folder and
    # W&B tag are `v<version>`, so that the results of each version stay available
    "version": None,
}
# Short names of the searched keys in the names of the configs (e.g. lr0.001_h128)
SHORT = {"training.lr": "lr", "training.node_hid_dim": "h", "training.node_out_dim": "o"}


class SpecError(ValueError):
    pass


def spec_path(name_or_path):
    """A spec file: a path, or the name of a spec of config/benchmark/ (e.g. `leaderboard`)."""
    if os.path.exists(name_or_path):
        return os.path.abspath(name_or_path)
    for name in (name_or_path, f"{name_or_path}.yml"):
        p = os.path.join(SPEC_DIR, name)
        if os.path.exists(p):
            return p
    known = sorted(f[:-4] for f in os.listdir(SPEC_DIR) if f.endswith(".yml")) if os.path.isdir(SPEC_DIR) else []
    raise SpecError(f"No spec file {name_or_path!r} (nor config/benchmark/{name_or_path}.yml; "
                    f"available: {', '.join(known) or 'none'})")


def _args(value, where):
    if value is None:
        return []
    if isinstance(value, str):
        value = value.split()
    if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
        raise SpecError(f"{where}: expected a list of CLI args (e.g. [--training.lr=0.001])")
    return [os.path.expandvars(a) for a in value]


def unset_vars(args):
    """Environment variables left unexpanded in args (not set)."""
    return sorted({m for a in args for m in re.findall(r"\$\{?(\w+)\}?", a)})


def _search(value, where):
    """{key: ("factors" | "values", [numbers])}, or {} for no search."""
    if value in (None, "none", False, {}):
        return {}
    if not isinstance(value, dict):
        raise SpecError(f"{where}: expected a mapping of config keys to factors, or `none`")
    out = {}
    for key, v in value.items():
        kind = "factors"
        if isinstance(v, dict):
            if set(v) - {"values", "factors"} or len(v) != 1:
                raise SpecError(f"{where}.{key}: expected a list of factors, or {{values: [...]}}")
            kind, v = next(iter(v.items()))
        if not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) for x in v):
            raise SpecError(f"{where}.{key}: expected a non-empty list of numbers")
        out[key] = (kind, list(v))
    return out


def _costs(value, spec_file):
    """{job id: estimated hours} of the `costs` file, or None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise SpecError("costs: expected the path of a JSON file {job id: estimated hours}")
    path = os.path.join(os.path.dirname(spec_file), os.path.expandvars(value))
    try:
        costs = json.load(open(path))
    except (OSError, ValueError) as e:
        raise SpecError(f"costs: cannot read {path}: {e}") from None
    if not isinstance(costs, dict) or not all(isinstance(v, (int, float)) for v in costs.values()):
        raise SpecError(f"costs: {path} should map job ids (<system>__<dataset>) to hours")
    return {k: float(v) for k, v in costs.items()}


def spec_version(jobs):
    """The `version` of the spec of the jobs of a benchmark (their `spec`): None when it has
    none, when the jobs come from several specs, or when the spec cannot be read."""
    names = {j.get("spec") for j in jobs} - {None, ""}
    if len(names) != 1:
        return None
    try:
        return load_spec(names.pop()).get("version")
    except (SpecError, OSError):
        return None


def load_spec(name_or_path):
    """The spec as a dict with all the defaults filled in: `systems` maps the id of each system to
    {model, name, family, args, dataset_args, datasets, search}."""
    path = spec_path(name_or_path)
    try:
        raw = yaml.safe_load(open(path)) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: invalid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise SpecError(f"{path}: expected a mapping")
    unknown = set(raw) - set(DEFAULTS) - {"datasets", "systems", "name", "description"}
    if unknown:
        raise SpecError(f"{path}: unknown keys {sorted(unknown)}")
    spec = {**copy.deepcopy(DEFAULTS), **{k: v for k, v in raw.items() if k != "systems"}}
    spec["path"] = path
    spec["name"] = raw.get("name") or os.path.splitext(os.path.basename(path))[0]
    spec["search"] = _search(spec["search"], "search")
    spec["costs"] = _costs(spec["costs"], path)
    if spec["version"] is not None and (not isinstance(spec["version"], int) or isinstance(spec["version"], bool)
                                        or spec["version"] < 1):
        raise SpecError(f"{path}: version: expected an integer >= 1, got {spec['version']!r}")
    if not isinstance(spec["follow"], dict):
        raise SpecError("follow: expected a mapping {key: key it follows}")
    if not isinstance(spec.get("run_n_times"), int) or spec["run_n_times"] < 1:
        raise SpecError("run_n_times: expected an integer >= 1")
    datasets = raw.get("datasets")
    if isinstance(datasets, str):
        datasets = [datasets]
    if not datasets or not all(isinstance(d, str) for d in datasets):
        raise SpecError("datasets: expected a list of dataset names")
    spec["datasets"] = list(dict.fromkeys(datasets))

    systems = raw.get("systems")
    if isinstance(systems, list):
        systems = {s: {} for s in systems}
    if not systems or not isinstance(systems, dict):
        raise SpecError("systems: expected a mapping (or a list) of system names")
    spec["systems"] = {}
    for sid, s in systems.items():
        s = s or {}
        where = f"systems.{sid}"
        if not isinstance(s, dict):
            raise SpecError(f"{where}: expected a mapping")
        unknown = set(s) - {"model", "name", "family", "args", "dataset_args", "datasets", "search"}
        if unknown:
            raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
        if "__" in sid:
            raise SpecError(f"{where}: ids cannot contain `__`")
        ds_args = s.get("dataset_args") or {}
        if not isinstance(ds_args, dict):
            raise SpecError(f"{where}.dataset_args: expected a mapping {{dataset: [args]}}")
        ds = s.get("datasets", spec["datasets"])
        spec["systems"][sid] = {
            "model": s.get("model", sid),
            "name": s.get("name"),
            "family": s.get("family"),
            "args": _args(s.get("args"), f"{where}.args"),
            "dataset_args": {d: _args(a, f"{where}.dataset_args.{d}") for d, a in ds_args.items()},
            "datasets": [ds] if isinstance(ds, str) else list(ds),
            "search": _search(s["search"], f"{where}.search") if "search" in s else spec["search"],
        }
        sys_ = spec["systems"][sid]
        sys_["unset"] = unset_vars(sys_["args"] + [a for v in sys_["dataset_args"].values() for a in v])
    return spec


# --------------------------------------------------------------------------------------------
# Coordinate search


def fmt_value(value, default):
    """A searched value: 3 significant digits for floats, an integer >= 1 for integers."""
    if isinstance(default, int) and not isinstance(default, bool):
        return max(1, int(round(value)))
    return float(f"{value:.3g}")


def fmt_name_value(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def config_name(values, search_keys):
    """Name of a config from its searched values, e.g. `lr0.001_h128` (`default` without search)."""
    if not search_keys:
        return "default"
    return "_".join(f"{SHORT.get(k, k.split('.')[-1])}{fmt_name_value(values[k])}" for k in search_keys)


def stage_candidates(search, defaults, best, stage):
    """Values of the configs of a stage of the coordinate search: the searched key of the stage
    takes each of its values (factors of its default, or absolute values), the keys of the
    previous stages keep their best value, and the next ones their default."""
    key, (kind, values) = list(search.items())[stage]
    out = []
    for v in values:
        vals = dict(best)
        vals[key] = fmt_value(defaults[key] * v if kind == "factors" else v, defaults[key])
        out.append(vals)
    return out


def config_args(values, defaults, follow):
    """CLI args of a config: its searched values, and the keys that follow one of them."""
    args = [f"--{k}={fmt_name_value(v)}" for k, v in values.items()]
    for k, leader in follow.items():
        if leader in values and k not in values and defaults.get(k) is not None \
                and defaults.get(k) == defaults.get(leader):
            args.append(f"--{k}={fmt_name_value(values[leader])}")
    return args


def rank_key(result, metric, tiebreak, is_default):
    """Sort key of a config: its metric, then its tie-break metric, then the default first. A
    missing or NaN metric ranks last."""

    def num(k):
        v = (result or {}).get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            return float("-inf")
        return v

    return (num(metric), num(tiebreak), is_default)
