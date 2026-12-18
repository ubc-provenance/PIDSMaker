"""The configs of config/ only hold the args that differ from those they include (`_include_yml`):
the args shared by all the systems are in base.yml, the default values of the methods in
default.yml."""

import os

import pytest
import yaml

from pidsmaker.config.pipeline import (
    ROOT_PROJECT_PATH,
    deep_merge_dicts,
    get_yml_file,
    load_yml_file_recursive,
)

pytestmark = pytest.mark.no_database

CONFIG = os.path.join(ROOT_PROJECT_PATH, "config")
# Folders of config/ without system configs
OTHER_FOLDERS = {"rules", "benchmark", "eval", "experiments", "tuned_baselines", "attack_edges"}


def system_configs():
    for root, _, files in os.walk(CONFIG):
        if os.path.relpath(root, CONFIG).split(os.sep)[0] in OTHER_FOLDERS:
            continue
        for f in files:
            if f.endswith(".yml"):
                yield os.path.relpath(os.path.join(root, f), CONFIG)


def leaves(config, path=()):
    for key, value in config.items():
        if isinstance(value, dict):
            yield from leaves(value, path + (key,))
        elif path + (key,) != ("_include_yml",):
            yield path + (key,), value


def get(config, path):
    for key in path:
        if not isinstance(config, dict) or key not in config:
            return None
        config = config[key]
    return config


@pytest.mark.parametrize("name", sorted(system_configs()))
def test_configs_only_hold_what_differs(name):
    with open(os.path.join(CONFIG, name)) as f:
        config = yaml.safe_load(f)
    includes = config.get("_include_yml") or []
    inherited = {}
    for include in [includes] if isinstance(includes, str) else includes:
        inherited = deep_merge_dicts(inherited, load_yml_file_recursive(get_yml_file(include)))

    # Same type too: 15 and 15.0 are hashed differently
    repeated = [
        ".".join(path)
        for path, value in leaves(config)
        if type(get(inherited, path)) is type(value) and get(inherited, path) == value
    ]
    assert not repeated, f"config/{name} sets args to the value it inherits: {repeated}"
