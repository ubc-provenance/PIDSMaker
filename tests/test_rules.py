"""Rule-based detection (`training.used_method: rules`)."""

import csv
import os

import numpy as np
import pytest
import wandb
import yaml

from pidsmaker import main
from pidsmaker.config import (
    get_runtime_required_args,
    get_yml_cfg,
    update_task_paths_to_restart,
)
from pidsmaker.config.config import TASK_ARGS
from pidsmaker.config.pipeline import ROOT_PROJECT_PATH, get_ruleset_text
from pidsmaker.config.rulesets import RulesetError, load_ruleset, parse_ruleset
from pidsmaker.detection.rule_engine import Events, ExternalAddresses, RuleEngine, matches
from pidsmaker.utils.loss_files import read_losses

RULES_DIR = os.path.join(ROOT_PROJECT_PATH, "config", "rules")

# Nodes of the synthetic events
ATTACKER, BROWSER, PAYLOAD, MALWARE, CHILD, PASSWD, EDITOR = range(7)

RULESET = """
nodes:
  external: {type: netflow, external: True}
  system_file: {type: file, path: ^/etc/}
edges:
  flow: EVENT_RECVFROM, EVENT_WRITE, EVENT_READ
tags:
  untrusted: {initial: external, propagate: "flow, EVENT_EXECUTE"}
  malware: {propagate: EVENT_CLONE}
rules:
  execution:
    edges: EVENT_EXECUTE
    src: untrusted
    tag_dst: malware
  modification:
    edges: EVENT_WRITE
    src: malware
    dst: system_file, not external
    score: 2
"""
NODE_SETS = {ATTACKER: ["external"], PASSWD: ["system_file"]}

# The attacker sends a payload, executed by a process whose child writes to a system file
ATTACK = [
    (ATTACKER, "EVENT_RECVFROM", BROWSER),
    (BROWSER, "EVENT_WRITE", PAYLOAD),
    (PAYLOAD, "EVENT_EXECUTE", MALWARE),
    (MALWARE, "EVENT_CLONE", CHILD),
    (CHILD, "EVENT_WRITE", PASSWD),
    (EDITOR, "EVENT_WRITE", PASSWD),
]


def make_events(events, times=None, **attributes):
    src, names, dst = zip(*events)
    vocabulary = sorted(set(names))
    return Events(
        src=np.array(src),
        dst=np.array(dst),
        times=np.arange(len(events)) if times is None else np.array(times),
        edge_types=np.array([vocabulary.index(name) for name in names]),
        vocabulary=vocabulary,
        attributes=attributes,
    )


def run(engine, events, *args, **kwargs):
    scores, alerts = engine.run(make_events(events, *args, **kwargs))
    return scores.tolist(), [(i, engine.ruleset.rules[r].name) for i, r, _ in alerts]


@pytest.fixture
def engine():
    return RuleEngine(parse_ruleset(yaml.safe_load(RULESET)), NODE_SETS)


@pytest.mark.no_database
class TestEngine:
    def test_tags_follow_the_events(self, engine):
        scores, alerts = run(engine, ATTACK)
        assert scores == [0, 0, 1, 0, 2, 0]
        assert alerts == [(2, "execution"), (4, "modification")]

    def test_order_of_events_matters(self, engine):
        # The payload is executed before it is written with data of the attacker
        events = [ATTACK[2], ATTACK[0], ATTACK[1], *ATTACK[3:]]
        assert run(engine, events) == ([0] * 6, [])

    def test_tags_are_kept_until_reset(self, engine):
        assert run(engine, ATTACK[:2])[1] == []
        assert run(engine, ATTACK[2:])[0] == [1, 0, 2, 0]
        run(engine, ATTACK[:2])
        engine.reset()
        assert run(engine, ATTACK[2:])[0] == [0, 0, 0, 0]

    def test_rule_with_several_matches_sums_the_scores(self):
        content = yaml.safe_load(RULESET)
        content["rules"]["execution_again"] = {"edges": "EVENT_EXECUTE", "score": 0.5}
        scores, alerts = run(RuleEngine(parse_ruleset(content), NODE_SETS), ATTACK)
        assert scores[2] == 1.5
        assert alerts[:2] == [(2, "execution"), (2, "execution_again")]

    def test_excluded_names_and_self_loops(self):
        content = yaml.safe_load(RULESET)
        content["rules"] = {
            "r": {
                "edges": "EVENT_CLONE",
                "src": "not malware",
                "tag_src": "malware",
                "tag_dst": "untrusted",
            }
        }
        engine = RuleEngine(parse_ruleset(content), NODE_SETS)
        assert run(engine, [(EDITOR, "EVENT_CLONE", EDITOR)] * 2)[0] == [1, 0]
        # Both tags were given to the only node of the event
        assert engine.masks[EDITOR] == engine.bits["malware"] | engine.bits["untrusted"]

    def test_no_events(self, engine):
        empty = np.array([], int)
        scores, alerts = engine.run(Events(empty, empty, empty, empty, []))
        assert len(scores) == 0 and alerts == []


def engine_of(**rule):
    return RuleEngine(parse_ruleset({"rules": {"rule": {"edges": "LogOn", **rule}}}), {})


def logons(*hosts):
    """Logons between hosts, given as "src>dst"."""
    return [(int(h.split(">")[0]), "LogOn", int(h.split(">")[1])) for h in hosts]


MINUTE = 60_000_000_000


@pytest.mark.no_database
class TestEventConditions:
    def test_categorical_attributes(self):
        success = (np.array([0, 1, 0]), ["Success", "Fail"])
        kinds = (np.array([0, 0, 1]), ["user", "computer"])
        events, attrs = logons("1>2", "1>2", "1>2"), {"success": success, "src_user_kind": kinds}
        assert run(engine_of(where={"success": "Fail"}), events, **attrs)[0] == [0, 1, 0]
        assert run(engine_of(where={"success": "Success, Fail"}), events, **attrs)[0] == [1, 1, 1]
        where = {"success": "Success", "src_user_kind": "not computer"}
        assert run(engine_of(where=where), events, **attrs)[0] == [1, 0, 0]

    def test_numeric_attributes(self):
        sizes = np.array([10.0, 100.0, np.nan])
        events = logons("1>2", "1>2", "1>2")
        assert run(engine_of(where={"bytes": ">= 100"}), events, bytes=sizes)[0] == [0, 1, 0]
        assert run(engine_of(where={"bytes": "< 100"}), events, bytes=sizes)[0] == [1, 0, 0]
        assert run(engine_of(where={"bytes": ">1e2"}), events, bytes=sizes)[0] == [0, 0, 0]

    def test_rules_have_their_own_conditions(self):
        rules = {
            "fail": {"edges": "LogOn", "where": {"success": "Fail"}},
            "any": {"edges": "LogOn", "score": 10},
            "success": {"edges": "LogOn", "where": {"success": "Success"}, "score": 100},
        }
        engine = RuleEngine(parse_ruleset({"rules": rules}), {})
        success = (np.array([0, 1]), ["Success", "Fail"])
        assert run(engine, logons("1>2", "1>2"), success=success)[0] == [110, 11]

    def test_new_pairs(self):
        engine = engine_of(new=True, where={"success": "Success"})
        # The failed logon 3>4 does not make the successful logon 3>4 known
        engine.learn(
            make_events(logons("1>2", "3>4"), success=(np.array([0, 1]), ["Success", "Fail"]))
        )
        success = (np.array([0, 0, 0]), ["Success"])
        events = logons("1>2", "2>1", "3>4")
        assert run(engine, events, success=success)[0] == [0, 1, 1]
        engine.reset()  # the training days are not forgotten
        assert run(engine, events, success=success)[0] == [0, 1, 1]

    def test_count_of_distinct_nodes(self):
        engine = engine_of(count={"by": "src", "distinct": "dst", "minutes": 60, "at_least": 2})
        # The score grows with the count, and repeated nodes count once
        events = logons("1>2", "1>2", "1>3", "9>4", "1>4")
        assert run(engine, events)[0] == [0, 0, 1, 0, 1.5]

    def test_count_of_events_in_the_last_minutes(self):
        engine = engine_of(count={"by": "src, dst", "minutes": 10, "at_least": 2})
        events = logons("1>2", "1>2", "1>3", "1>2", "1>2")
        times = [0, 9 * MINUTE, 9 * MINUTE, 19 * MINUTE, 20 * MINUTE]
        assert run(engine, events, times=times)[0] == [0, 1, 0, 0, 1]

    def test_counts_continue_until_reset(self):
        engine = engine_of(count={"by": "src", "minutes": 60, "at_least": 2})
        assert run(engine, logons("1>2"))[0] == [0]
        engine.reset_tags()  # e.g. a new day
        assert run(engine, logons("1>2"))[0] == [1]
        engine.reset()
        assert run(engine, logons("1>2"))[0] == [0]

    def test_tags_are_only_given_when_the_count_is_reached(self):
        rules = {
            "burst": {
                "edges": "LogOn",
                "count": {"by": "src", "minutes": 60, "at_least": 2},
                "tag_src": "suspicious",
            },
            "logoff": {"edges": "LogOff", "src": "suspicious"},
        }
        engine = RuleEngine(parse_ruleset({"tags": {"suspicious": {}}, "rules": rules}), {})
        logoff = [(1, "LogOff", 2)]
        assert run(engine, logons("1>2") + logoff)[0] == [0, 0]
        assert run(engine, logons("1>2") + logoff)[0] == [1, 1]


@pytest.mark.no_database
class TestNodeSets:
    @pytest.mark.parametrize(
        "ip, external",
        [
            ("81.49.200.166", True),
            ("2001:4860:4860::8888", True),
            ("128.55.12.73", False),  # local network
            ("10.0.6.23", False),
            ("127.0.0.1", False),
            ("224.0.0.252", False),
            ("255.255.255.255", False),
            ("0.0.0.0", False),
            ("::ffff:10.0.0.1", False),
            ("::ffff:81.49.200.166", True),
            ("localhost", False),
            ("", False),
            (None, False),
        ],
    )
    def test_external_addresses(self, ip, external):
        assert (ip in ExternalAddresses(["128.55.12.0/24"])) == external

    def test_null_attributes_never_match(self):
        (node_set,) = parse_ruleset(
            {
                "nodes": {"any": {"type": "file", "path": ".*"}},
                "rules": {"r": {"edges": "EVENT_READ"}},
            }
        ).nodes["any"]
        addresses = ExternalAddresses()
        assert matches(node_set, {"path": "/tmp/a"}, addresses)
        assert not matches(node_set, {"path": None}, addresses)
        assert not matches(node_set, {"path": "None"}, addresses)


@pytest.mark.no_database
class TestRulesetFiles:
    @pytest.mark.parametrize("name", sorted(os.listdir(RULES_DIR)))
    def test_rulesets_are_valid(self, name):
        with open(os.path.join(RULES_DIR, name)) as f:
            assert load_ruleset(f.read()).rules

    def test_invalid_yaml(self):
        with pytest.raises(RulesetError, match="not valid YAML"):
            load_ruleset("rules: {")

    @pytest.mark.parametrize(
        "section, name, definition, message",
        [
            ("nodes", "n", {"type": "typo"}, "needs a `type`"),
            ("nodes", "n", {"type": "file", "remote_ip": "1"}, "unknown keys"),
            ("nodes", "n", {"type": "file", "external": True}, "unknown keys"),
            ("nodes", "n", {"type": "file", "path": "("}, "not a valid regex"),
            ("edges", "e", "EVENT_TYPO", "unknown edge types"),
            ("tags", "t", {"initial": "typo"}, "not in `nodes`"),
            ("tags", "t", {"propagate": "EVENT_TYPO"}, "neither an edge type"),
            ("tags", "system_file", {}, "both a tag and a set"),
            ("rules", "r", {"src": "untrusted"}, "no `edges`"),
            ("rules", "r", {"edges": "flow", "src": "typo"}, "neither in `nodes` nor in `tags`"),
            ("rules", "r", {"edges": "flow", "tag_dst": "system_file"}, "not in `tags`"),
            ("rules", "r", {"edges": "flow", "score": "high"}, "`score`"),
            ("rules", "r", {"edges": "flow", "sore": 1}, "unknown keys"),
            ("rules", "r", {"edges": "LogOn", "where": {"typo": 1}}, "unknown attribute"),
            ("rules", "r", {"edges": "LogOn", "where": {"success": "typo"}}, "unknown `success`"),
            ("rules", "r", {"edges": "LogOn", "where": {"bytes": "many"}}, "needs a comparison"),
            ("rules", "r", {"edges": "LogOn", "where": {"bytes": ">= 1.2.3"}}, "needs a comparison"),
            ("rules", "r", {"edges": "LogOn", "new": "yes"}, "should be a boolean"),
            (
                "rules",
                "r",
                {"edges": "LogOn", "count": {"by": "host", "minutes": 1, "at_least": 1}},
                "`by`",
            ),
            (
                "rules",
                "r",
                {
                    "edges": "LogOn",
                    "count": {"by": "src", "distinct": "src", "minutes": 1, "at_least": 1},
                },
                "`distinct`",
            ),
            ("rules", "r", {"edges": "LogOn", "count": {"by": "src", "at_least": 1}}, "`minutes`"),
        ],
    )
    def test_errors(self, section, name, definition, message):
        content = yaml.safe_load(RULESET)
        content[section][name] = definition
        with pytest.raises(RulesetError, match=message):
            parse_ruleset(content)

    def test_rules_are_required(self):
        with pytest.raises(RulesetError, match="no `rules`"):
            parse_ruleset({"nodes": {}})
        with pytest.raises(RulesetError, match="score of 0"):
            parse_ruleset({"rules": {"r": {"edges": "EVENT_READ", "score": 0}}})


def prepare_cfg(artifact_dir, system="rules", **custom_args):
    args, _ = get_runtime_required_args(return_unknown_args=True, args=[system, "CLEARSCOPE_E3"])
    args.__dict__["artifact_dir"] = os.path.join(str(artifact_dir), "rules") + "/"
    args.__dict__["evaluation.save_figures"] = False
    for name, value in custom_args.items():
        args.__dict__[name.replace("__", ".")] = value
    cfg = get_yml_cfg(args)
    cfg._test_mode = True
    cfg._use_cpu = True
    return cfg


def write_ruleset(path, **rule):
    path.write_text(yaml.safe_dump({"rules": {"rule": {"edges": "EVENT_READ", **rule}}}))
    return str(path)


@pytest.mark.no_database
class TestConfig:
    def test_editing_the_ruleset_only_changes_the_detection(self, tmp_path):
        def task_paths(**rule):
            ruleset = write_ruleset(tmp_path / "ruleset.yml", **rule)
            cfg = prepare_cfg(tmp_path, training__rules__ruleset=ruleset)
            return {task: getattr(cfg, task)._task_path for task in TASK_ARGS}

        before, same, after = task_paths(), task_paths(), task_paths(score=2.0)
        assert before == same
        changed = {task for task in TASK_ARGS if before[task] != after[task]}
        assert changed == {"training", "evaluation", "triage"}

    def test_editing_the_ruleset_during_a_run_has_no_effect(self, tmp_path):
        ruleset = write_ruleset(tmp_path / "ruleset.yml", score=1.0)
        cfg = prepare_cfg(tmp_path, training__rules__ruleset=ruleset)
        before = cfg.training._task_path
        write_ruleset(tmp_path / "ruleset.yml", score=2.0)
        update_task_paths_to_restart(cfg)  # before each task
        assert cfg.training._task_path == before
        assert load_ruleset(get_ruleset_text(cfg)).rules[0].score == 1.0

    @pytest.mark.parametrize(
        "args, message",
        [
            ({"training__rules__ruleset": "typo"}, "Unknown ruleset"),
            ({"training__rules__ruleset": "/typo.yml"}, "not found"),
            ({"transformation__used_methods": "undirected"}, "requires `transformation"),
            ({"featurization__used_method": "only_type"}, "requires `featurization"),
        ],
    )
    def test_errors(self, tmp_path, args, message):
        with pytest.raises(ValueError, match=message):
            prepare_cfg(tmp_path, **args)

    def test_models_need_features(self, tmp_path):
        with pytest.raises(ValueError, match="requires `training.used_method=rules`"):
            prepare_cfg(tmp_path, system="threatrace", featurization__used_method="none")

    def test_rulesets_are_not_systems(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown model"):
            prepare_cfg(tmp_path, system="information_flow")

    def test_ruleset_must_apply_to_the_dataset(self, tmp_path):
        ruleset = write_ruleset(tmp_path / "ruleset.yml", edges="MODULE_LOADED")
        with pytest.raises(ValueError, match="No rule"):
            prepare_cfg(tmp_path, training__rules__ruleset=ruleset)


class TestPipeline:
    @pytest.fixture(autouse=True)
    def disable_wandb(self):
        wandb.init(mode="disabled")

    def test_default_ruleset(self, artifact_dir):
        main.main(prepare_cfg(artifact_dir))

    @pytest.mark.parametrize(
        "evaluation, args",
        [
            ("node_evaluation", {"threshold_method": "max_val_loss"}),
            ("tw_evaluation", {"threshold_method": "fixed_zero"}),
            ("node_tw_evaluation", {"threshold_method": "fixed_zero"}),
            (
                "edge_evaluation",
                {"threshold_method": "fixed_zero", "malicious_edge_selection": "both_nodes"},
            ),
        ],
    )
    def test_evaluations(self, artifact_dir, tmp_path, evaluation, args):
        ruleset = write_ruleset(tmp_path / "ruleset.yml")
        args = {f"evaluation__{evaluation}__{name}": value for name, value in args.items()}
        main.main(
            prepare_cfg(
                artifact_dir,
                training__rules__ruleset=ruleset,
                evaluation__used_method=evaluation,
                **args,
            )
        )

    def test_triage(self, artifact_dir, tmp_path):
        main.main(
            prepare_cfg(
                artifact_dir,
                training__rules__ruleset=write_ruleset(tmp_path / "ruleset.yml"),
                triage__used_method="depimpact",
                triage__depimpact__used_method="1-hop",
                triage__depimpact__score_method="degree",
                triage__depimpact__workers=1,
            )
        )

    def test_scores_and_alerts(self, artifact_dir, tmp_path):
        ruleset = write_ruleset(tmp_path / "ruleset.yml", score=3.0)
        cfg = prepare_cfg(artifact_dir, training__rules__ruleset=ruleset)
        main.main(cfg)

        losses_dir = os.path.join(cfg.training._edge_losses_dir, "test", "model_epoch_0")
        files = os.listdir(losses_dir)
        assert files
        num_alerts = 0
        for name in files:
            df = read_losses(os.path.join(losses_dir, name))
            is_read = df["edge_type"] == 4  # EVENT_READ
            assert (df["loss"] == np.where(is_read, 3.0, 0.0)).all()
            assert df["time"].is_monotonic_increasing
            num_alerts += int(is_read.sum())
        assert num_alerts > 0

        with open(os.path.join(cfg.training._task_path, "alerts", "test.csv")) as f:
            alerts = list(csv.DictReader(f))
        assert sum(int(alert["events"]) for alert in alerts) == num_alerts
        assert {alert["edge_type"] for alert in alerts} == {"EVENT_READ"}
