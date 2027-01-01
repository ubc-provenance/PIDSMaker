"""CAPTAIN (`training.used_method: captain`)."""

import json
import os

import duckdb
import numpy as np
import pytest
import wandb

from pidsmaker import main
from pidsmaker.config import get_runtime_required_args, get_yml_cfg
from pidsmaker.detection.captain import events as captain_events
from pidsmaker.detection.captain.engine import ALARMS, replay
from pidsmaker.detection.captain.parameters import Parameters, default_tags
from pidsmaker.detection.captain.stream import (
    EVENT_TYPES,
    FILE,
    NETFLOW,
    NO_NODE,
    PROCESS,
    build_stream,
)
from pidsmaker.detection.training_methods.captain_training import (
    Window,
    alarmed_nodes,
    load_parameters,
    node_scores,
    save_parameters,
)
from pidsmaker.detection.training_methods.rule_detection import read_events
from pidsmaker.utils.database import ParquetConnection
from pidsmaker.utils.loss_files import read_losses
from pidsmaker.utils.utils import get_all_graphs_for_dates, ns_time_to_datetime_US

SECOND = 10**9
KINDS = {"sshd": PROCESS, "sh": PROCESS, "malware": PROCESS, "1.2.3.4": NETFLOW}

# A process receives a payload and executes it. The payload contacts the attacker, modifies a file,
# sends secrets and removes itself
ATTACK = [
    ("sshd", "read", "1.2.3.4"),
    ("sshd", "create", "/tmp/payload"),
    ("sshd", "write", "/tmp/payload"),
    ("sshd", "clone", "sh"),
    ("sh", "execve", "/tmp/payload"),  # the data of a benign process is reset
    ("sh", "read", "1.2.3.4"),
    ("sh", "write", "/bin/ls"),
    ("sh", "read", "/etc/passwd"),
    ("sh", "write", "1.2.3.4"),
    ("sh", "remove", "/tmp/payload"),
]


def make_stream(events, flags=(), times=None, process_ids=None, **kwargs):
    """Stream of (subject, event type, object[, second object]), whose names identify the nodes.

    process_ids: {name: (pid, ppid)}. By default, each node is a process.
    """
    nodes = list(dict.fromkeys(node for s, _, *objects in events for node in (s, *objects)))
    columns = np.full((3, len(events)), NO_NODE)
    for i, (subject, _, *objects) in enumerate(events):
        for column, node in enumerate([subject, *objects]):
            columns[column, i] = nodes.index(node)

    def node_info(node_ids):
        kinds = [KINDS.get(nodes[i], FILE) for i in node_ids]
        ids = [(process_ids or {}).get(nodes[i], (("node", i), None)) for i in node_ids.tolist()]
        return kinds, [pid for pid, _ in ids], [ppid for _, ppid in ids]

    return build_stream(
        np.arange(1, len(events) + 1) * SECOND if times is None else np.array(times),
        np.array([EVENT_TYPES.index(event_type) for _, event_type, *_ in events]),
        columns,
        columns,
        flag=np.array([i in flags for i in range(len(events))]),
        name_values=nodes,
        node_info=node_info,
        **kwargs,
    )


def alarms_of(stream, parameters=None, attenuation=0, decay=0, **kwargs):
    alarms, _ = replay(stream, parameters or Parameters(), attenuation, decay, **kwargs)
    return [(int(stream.row[i]), ALARMS[alarm]) for i, alarm, _ in alarms]


@pytest.mark.no_database
class TestStream:
    def test_nodes_and_keys(self):
        stream = make_stream([("sh", "rename", "a", "b"), ("sh", "exit"), ("sh", "read", "a")])
        assert stream.node_name == ["sh", "a", "b"]
        assert [stream.keys[k] for k in stream.key] == [
            ("sh", "rename", "a", "b"),
            ("sh", "exit"),
            ("sh", "read", "a"),
        ]
        assert stream.dst.tolist() == [1, NO_NODE, 1]
        assert stream.dst2.tolist() == [2, NO_NODE, NO_NODE]

    def test_repeated_events_are_skipped(self):
        events = [("sh", "read", "a")] * 3 + [("sh", "read", "b"), ("sh", "read", "a")]
        assert make_stream(events).row.tolist() == [0, 3, 4]
        assert len(make_stream(events, skip_repeated=False)) == 5

    def test_no_events(self):
        stream = make_stream([])
        assert len(stream) == 0 and alarms_of(stream) == []


@pytest.mark.no_database
class TestRules:
    def test_attack(self):
        assert alarms_of(make_stream(ATTACK)) == [
            (1, "MaliciousFileCreation"),
            (4, "FileExec"),
            (6, "FileCorruption"),
            (8, "DataLeak"),
            (9, "RemoveIndicator"),
        ]

    def test_order_of_simultaneous_events_matters(self):
        times = [SECOND] * len(ATTACK)
        assert len(alarms_of(make_stream(ATTACK, times=times))) == 5
        assert alarms_of(make_stream([ATTACK[4], *ATTACK[:4]], times=times[:5])) == [
            (2, "MaliciousFileCreation")
        ]

    def test_arguments_of_system_calls(self):
        events = [
            ("sshd", "read", "1.2.3.4"),
            ("sshd", "create", "/tmp/payload"),
            ("sshd", "chmod", "/tmp/payload"),
            ("sshd", "mprotect"),
            ("sshd", "set_uid"),
        ]
        creation = (1, "MaliciousFileCreation")
        assert alarms_of(make_stream(events)) == [creation]
        assert alarms_of(make_stream(events, flags=(2, 3, 4))) == [
            creation,
            (2, "MkFileExecutable"),
            (3, "MkMemExecutable"),
            (4, "PrivilegeEscalation"),
        ]

    def test_files_created_by_the_process_are_not_corrupted(self):
        events = [("sshd", "create", "/tmp/a"), ("sshd", "read", "1.2.3.4")]
        corruption = [("sshd", "write", "/tmp/a"), ("sshd", "write", "/tmp/b")]
        assert alarms_of(make_stream(events + corruption)) == [(3, "FileCorruption")]

    def test_alarms_are_raised_once_except_in_training(self):
        events = [ATTACK[0], *[("sshd", "write", f) for f in ("/bin/ls", "1.2.3.4") * 2]]
        parameters = Parameters(lam={("sshd", "write", "/bin/ls"): 1.0})  # /bin/ls stays trusted
        stream = make_stream(events)
        assert alarms_of(stream, parameters) == [(1, "FileCorruption")]
        assert alarms_of(stream, parameters, train=True) == [
            (1, "FileCorruption"),
            (3, "FileCorruption"),
        ]

    def test_tags_recover_with_time(self):
        events = [ATTACK[0], ("sshd", "write", "1.2.3.4"), ("sshd", "write", "/bin/ls")]
        times = [SECOND, 100 * SECOND, 101 * SECOND]
        assert alarms_of(make_stream(events, times=times)) == [(2, "FileCorruption")]
        assert alarms_of(make_stream(events, times=times), decay=2) == []

    def test_time_going_backwards(self):
        events = [("sh", "read", "1.2.3.4"), ("sh", "write", "a"), ("sh", "write", "b")]
        same = alarms_of(make_stream(events, times=[9000 * SECOND] * 3), decay=2)
        back = make_stream(events, times=[9000 * SECOND, 9000 * SECOND, SECOND])
        assert alarms_of(back, decay=2) == same == [(1, "FileCorruption"), (2, "FileCorruption")]

    @pytest.mark.parametrize(
        "process_ids, exits, inherits",
        [
            (None, False, False),
            ({"sshd": (10, None), "sh": (10, None)}, False, True),  # same process
            ({"sshd": (10, None), "sh": (10, None)}, True, False),  # reused identifier
            ({"sshd": (10, None), "sh": (11, 10)}, False, True),  # child
            ({"sshd": (10, None), "sh": (11, 10)}, True, False),
        ],
    )
    def test_inheritance_by_process_ids(self, process_ids, exits, inherits):
        events = [("sshd", "read", "1.2.3.4"), ("sh", "write", "/bin/ls")]
        if exits:
            events.insert(1, ("sshd", "exit"))
        stream = make_stream(events, process_ids=process_ids)
        expected = [(len(events) - 1, "FileCorruption")] if inherits else []
        assert alarms_of(stream) == expected
        _, gradients = replay(stream, Parameters(), 0, 0, train=True)
        assert (int(stream.key[0]) in gradients.lam) == inherits

    def test_learned_parameters(self):
        stream = make_stream([ATTACK[0], ATTACK[2], ("sshd", "write", "/bin/ls")])
        key = ("sshd", "write", "/bin/ls")
        assert len(alarms_of(stream)) == 2  # both files were trusted
        assert alarms_of(stream, Parameters(alpha={(NETFLOW, "1.2.3.4"): 0.8})) == []
        assert alarms_of(stream, Parameters(lam={("sshd", "read", "1.2.3.4"): 0.8})) == []
        thresholds = [0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        assert alarms_of(stream, Parameters(tau={key: thresholds})) == [(1, "FileCorruption")]

    def test_default_tags(self):
        assert default_tags(NETFLOW, "1.2.3.4") == (0, 1)
        assert default_tags(FILE, "/etc/passwd") == (1, 0)
        assert default_tags(FILE, None) == default_tags(FILE, "/bin/ls") == (1, 1)


@pytest.mark.no_database
class TestTraining:
    parameters = {
        "alpha": {(NETFLOW, "1.2.3.4"): 0.1},
        "lam": {("sshd", "read", "1.2.3.4"): 0.2, ("sh", "read", "/etc/passwd"): 0.3},
        "tau": {("sh", "write", "/bin/ls"): [0.5, 0.5, 0.45, 0.5, 0.5, 0.5, 0.5, 0.5]},
    }

    @pytest.mark.parametrize(
        "name, key, index",
        [
            ("lam", ("sshd", "read", "1.2.3.4"), None),
            ("lam", ("sh", "read", "/etc/passwd"), None),
            ("tau", ("sh", "write", "/bin/ls"), 2),
            ("alpha", (NETFLOW, "1.2.3.4"), None),
        ],
    )
    def test_gradients(self, name, key, index):
        # /tmp/payload is not executed, as the original does not differentiate all the tags it sets
        events = [e for e in ATTACK if e[1] not in ("execve", "remove")]
        stream = make_stream(events)

        def run(shift=0.0):
            values = {n: dict(v) for n, v in self.parameters.items()}
            if index is None:
                values[name][key] += shift
            else:
                values[name][key] = list(values[name][key])
                values[name][key][index] += shift
            return replay(stream, Parameters(**values), 0, 0, train=True)[1]

        gradients = run()
        assert gradients.num_alarms > 1
        if name == "alpha":
            gradient = sum(gradients.nodes[stream.node_name.index(key[1])])
        else:
            gradient = getattr(gradients, name)[stream.keys.index(key)]
            gradient = gradient if index is None else gradient[index]
        numerical = (run(1e-6).loss - run(-1e-6).loss) / 2e-6
        assert gradient == pytest.approx(numerical, rel=1e-4) and gradient != 0

    def test_false_alarms_disappear(self):
        stream = make_stream([ATTACK[0], ATTACK[2], ("sshd", "write", "/bin/ls")])
        parameters = Parameters()
        losses = []
        for _ in range(50):
            _, gradients = replay(stream, parameters, 0, 0, train=True)
            losses.append(parameters.update(gradients, stream, 0.01, 0.1, 0.1, 0.1))
        assert losses[-1] < losses[0]
        assert alarms_of(stream, parameters) == []

    def test_regularization_forgets_unused_parameters(self):
        parameters = Parameters(lam={("a", "read", "b"): 0.5}, alpha={(FILE, "b"): 0.5})
        parameters.tau[("a", "read", "b")] = [0.4] * 8
        stream = make_stream([])
        _, gradients = replay(stream, parameters, 0, 0, train=True)
        for _ in range(200):
            parameters.update(gradients, stream, 0.1, 1, 1, 1)
        assert not parameters.alpha and not parameters.tau
        # `lam` is only updated in the epochs where it has gradients
        assert parameters.lam == {("a", "read", "b"): 0.5}


@pytest.mark.no_database
def test_node_scores():
    def window(start, end, *nodes):
        nodes = np.array(nodes)
        return Window(start, end, nodes, nodes, np.full(len(nodes), start))

    windows = [window(10, 19, 1, 2), window(20, 29, 1, 3), window(30, 39, 3, 4)]
    alarmed = [
        (12, 1, 0.1),
        (19, 1, 0.4),  # highest margin of the window
        (20, 1, 0.2),
        (35, 1, 0.3),  # not in the graph of this window: counted in the previous one
        (12, 4, 0.5),  # only in a later window
        (35, 9, 0.6),  # in no graph
    ]
    scores, unknown = node_scores(windows, alarmed)
    assert [s.tolist() for s in scores] == [[0.4, 0], [0.3, 0], [0, 0.5]]
    assert unknown == {9}


@pytest.mark.no_database
def test_alarmed_nodes():
    stream = make_stream(ATTACK)
    alarms, _ = replay(stream, Parameters(), 0, 0)
    name_of = dict(zip(stream.node_ids, stream.node_name))
    names = {name_of[node] for _, node, _ in alarmed_nodes(stream, alarms)}
    # /bin/ls is the victim of a corruption
    assert names.isdisjoint({"/bin/ls", "/etc/passwd"}) and {"sshd", "sh"} <= names


def prepare_cfg(artifact_dir, dataset="CLEARSCOPE_E3", **custom_args):
    args, _ = get_runtime_required_args(return_unknown_args=True, args=["captain", dataset])
    args.__dict__["artifact_dir"] = os.path.join(str(artifact_dir), "captain") + "/"
    args.__dict__["evaluation.save_figures"] = False
    args.__dict__["training.num_epochs"] = 3
    for name, value in custom_args.items():
        args.__dict__[name.replace("__", ".")] = value
    cfg = get_yml_cfg(args)
    cfg._test_mode = True
    cfg._use_cpu = True
    return cfg


@pytest.mark.no_database
class TestConfig:
    def test_invalid_configs(self, tmp_path):
        with pytest.raises(ValueError, match="requires `featurization.used_method=none`"):
            prepare_cfg(tmp_path, featurization__used_method="only_type")
        with pytest.raises(ValueError, match="requires the system calls of a DARPA TC dataset"):
            prepare_cfg(tmp_path, dataset="LANL")
        for evaluation in ("edge_evaluation", "queue_evaluation"):
            with pytest.raises(ValueError, match="CAPTAIN scores nodes"):
                prepare_cfg(tmp_path, evaluation__used_method=evaluation)

    @pytest.mark.parametrize("dataset, attenuation", [("CADETS_E3", 0.2), ("THEIA_E3", 0)])
    def test_tuned(self, tmp_path, dataset, attenuation):
        cfg = prepare_cfg(tmp_path, dataset=dataset, tuned=True)
        assert cfg.training.captain.attenuation == attenuation


@pytest.mark.no_database
def test_parameters_file(tmp_path):
    parameters = Parameters(
        {(FILE, "/tmp/a"): 0.1, (NETFLOW, None): 0.2},
        {("sh", "read", "/tmp/a"): 1 / 3},
        {("sh", "rename", "/tmp/a", None): [0.1] * 8},
    )
    save_parameters(tmp_path / "parameters.json", parameters)
    assert vars(load_parameters(tmp_path / "parameters.json")) == vars(parameters)


@pytest.mark.no_database
class TestReader:
    """On a small dataset with the tables of DARPA TC."""

    DATE = "2018-04-06"
    START = 1522987200 * SECOND  # midnight, US/Eastern

    def write_dataset(self, path, details=False):
        t = self.START
        tables = {
            "subject_node_table": "SELECT * FROM (VALUES ('p', NULL, 'sshd', 0), "
            "('q', '/bin/sh', 'sh -c ls', 1)) t(node_uuid, path, cmd, index_id)",
            "file_node_table": "SELECT * FROM (VALUES ('f', '/tmp/payload', 2), "
            "('g', NULL, 4)) t(node_uuid, path, index_id)",
            "netflow_node_table": "SELECT 'n' AS node_uuid, '10.0.0.1' AS src_addr, "
            "'1.2.3.4' AS dst_addr, 3 AS index_id",
            # Stored by event_uuid, unlike in the logs (_id)
            "event_table": "SELECT * FROM (VALUES "
            f"('2', 'EVENT_EXECUTE', '1', 'a', {t}::BIGINT, 4), "
            f"('0', 'EVENT_WRITE', '2', 'b', {t}, 2), "
            f"('3', 'EVENT_RECVFROM', '0', 'c', {t}, 1), "
            f"('0', 'EVENT_FORK', '1', 'd', {t}, 3), "
            f"('0', 'EVENT_CLOSE', '2', 'e', {t}, 5), "
            f"('0', 'EVENT_EXIT', '0', 'f', {t} + 1, 6), "
            f"('0', 'EVENT_WRITE', '2', 'g', {t} + {24 * 3600 * SECOND}, 7)"
            ") t(src_index_id, operation, dst_index_id, event_uuid, timestamp_rec, _id)",
        }
        if details:
            tables[captain_events.PROCESS_DETAILS_TABLE] = (
                "SELECT * FROM (VALUES (0, 10, NULL), (1, 11, 10)) t(index_id, pid, ppid)"
            )
            tables[captain_events.EVENT_DETAILS_TABLE] = (
                "SELECT * FROM (VALUES "
                f"(1, {t}::BIGINT, 'chmod', 0, 2, NULL, '/etc/passwd', NULL, 1), "
                f"(0, {t}, 'rename', 0, 2, 4, '/tmp/a', '/tmp/b', 0)) t(position, "
                "timestamp_rec, type, subject_id, object_id, object2_id, object_name, "
                "object2_name, risky)"
            )
        manifest = {"tables": {}}
        for table, sql in tables.items():
            (path / table).mkdir()
            duckdb.sql(sql).write_parquet(str(path / table / "part-00000.parquet"))
            manifest["tables"][table] = {"files": ["part-00000.parquet"]}
        (path / "manifest.json").write_text(json.dumps(manifest))
        return ParquetConnection(str(path))

    def read(self, tmp_path, details, process_ids=False):
        cfg = prepare_cfg(
            tmp_path / "a",
            dataset="CADETS_E3",
            training__captain__event_details=details,
            training__captain__process_ids=process_ids,
        )
        path = tmp_path / "dataset"
        path.mkdir()
        with self.write_dataset(path, details or process_ids) as connect:
            return captain_events.EventReader(cfg, connect).read([self.DATE])

    def test_event_table(self, tmp_path):
        stream = self.read(tmp_path, details=False)
        assert [stream.keys[k] for k in stream.key] == [
            ("sshd", "read", "1.2.3.4"),
            ("sshd", "write", "/tmp/payload"),
            ("sshd", "clone", "/bin/sh"),
            ("/bin/sh", "execve", "/tmp/payload"),
            ("sshd", "exit"),
        ]
        assert alarms_of(stream) == [(1, "FileCorruption"), (3, "FileExec")]

    def test_no_dates(self, tmp_path):
        cfg = prepare_cfg(tmp_path, dataset="CADETS_E3")
        (tmp_path / "dataset").mkdir()
        with self.write_dataset(tmp_path / "dataset") as connect:
            assert len(captain_events.EventReader(cfg, connect).read([])) == 0

    def test_event_details(self, tmp_path):
        stream = self.read(tmp_path, details=True)
        assert [stream.keys[k] for k in stream.key] == [
            ("sshd", "rename", "/tmp/a", "/tmp/b"),
            ("sshd", "chmod", "/etc/passwd"),
        ]
        assert stream.flag.tolist() == [False, True]
        assert stream.node_pid[0] == ("node", 0)  # each node is a process

    @pytest.mark.parametrize("details", [False, True])
    def test_process_ids(self, tmp_path, details):
        stream = self.read(tmp_path, details, process_ids=True)
        assert stream.node_pid[0] == 10
        if not details:
            assert (stream.node_pid[1], stream.node_ppid[1]) == (11, 10)

    @pytest.mark.parametrize(
        "option, table",
        [("event_details", "event_details_table"), ("process_ids", "process_details_table")],
    )
    def test_missing_table(self, tmp_path, option, table):
        cfg = prepare_cfg(tmp_path, **{f"training__captain__{option}": True})
        (tmp_path / "dataset").mkdir()
        with self.write_dataset(tmp_path / "dataset") as connect:
            with pytest.raises(ValueError, match=f"no `{table}`"):
                captain_events.EventReader(cfg, connect)


class TestPipeline:
    @pytest.fixture(autouse=True)
    def disable_wandb(self):
        wandb.init(mode="disabled")

    @pytest.mark.parametrize(
        "evaluation", ["node_evaluation", "tw_evaluation", "node_tw_evaluation"]
    )
    def test_evaluations(self, artifact_dir, evaluation):
        cfg = prepare_cfg(artifact_dir, evaluation__used_method=evaluation)
        method = cfg.evaluation[evaluation]
        assert method.threshold_method == "fixed_zero"
        # The other node of an alarm can be the victim of the attack
        assert not method.get("use_dst_node_loss") and not method.get("use_kmeans")
        main.main(cfg)

    def test_outputs(self, artifact_dir):
        cfg = prepare_cfg(artifact_dir)
        main.main(cfg)
        with open(os.path.join(cfg.training._task_path, "parameters.json")) as f:
            assert set(json.load(f)) == {"alpha", "lam", "tau"}
        for split in ("val", "test"):
            assert os.path.exists(os.path.join(cfg.training._task_path, "alarms", f"{split}.csv"))
            losses_dir = os.path.join(cfg.training._edge_losses_dir, split, "model_epoch_2")
            files = {name.rsplit(".", 1)[0]: name for name in os.listdir(losses_dir)}
            dates = getattr(cfg.dataset, f"{split}_dates")
            graphs = get_all_graphs_for_dates(cfg.transformation._graphs_dir, dates)
            assert graphs
            for path in graphs:  # same windows and nodes as the other systems
                events = read_events(path)
                times = (int(events.times[0]), int(events.times[-1]))
                name = "~".join(ns_time_to_datetime_US(t, cfg.dataset.timezone) for t in times)
                df = read_losses(os.path.join(losses_dir, files.pop(name)))
                assert (df["loss"] >= 0).all() and df["srcnode"].is_unique
                assert set(df["srcnode"]) == {*events.src.tolist(), *events.dst.tolist()}
            assert not files

    def test_weights(self, tmp_path):
        cfg = prepare_cfg(tmp_path / "trained", save_weights=True)
        main.main(cfg)
        weights = os.path.join(cfg.training._trained_models_dir, "model_epoch_2")
        assert os.listdir(weights) == ["parameters.json"]

        loaded = prepare_cfg(tmp_path / "loaded", from_weights=True)
        loaded._from_weights_path = weights
        main.main(loaded)

        def alarms(cfg):
            with open(os.path.join(cfg.training._task_path, "alarms", "test.csv")) as f:
                return f.read()

        assert alarms(loaded) == alarms(cfg)
