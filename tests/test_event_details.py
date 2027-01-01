"""Details of events read by CAPTAIN (`dataset_preprocessing/darpa_tc/add_event_details.py`)."""

import importlib.util
import json
import os

import duckdb
import pytest

from pidsmaker.config.pipeline import ROOT_PROJECT_PATH

pytestmark = pytest.mark.no_database

SCRIPT = os.path.join(
    ROOT_PROJECT_PATH, "dataset_preprocessing", "darpa_tc", "add_event_details.py"
)
UUID = "com.bbn.tc.schema.avro.cdm18.UUID"


@pytest.fixture(scope="module")
def script():
    if not os.path.exists(SCRIPT):
        pytest.skip("not in the wheel")
    import sys

    sys.path.insert(0, os.path.dirname(SCRIPT))
    try:
        spec = importlib.util.spec_from_file_location("add_event_details", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def subject(uuid, pid, parent=None, **properties):
    return "Subject", {
        "uuid": uuid,
        "type": "SUBJECT_PROCESS",
        "cid": pid,
        "parentSubject": parent and {UUID: parent},
        "properties": {"map": properties},
    }


def file(uuid, file_type="FILE_OBJECT_FILE", **properties):
    base = {"properties": {"map": properties}}
    return "FileObject", {"uuid": uuid, "type": file_type, "baseObject": base}


def event(
    kind, src, dst=None, dst2=None, name=None, path=None, path2=None, mode=None, **properties
):
    def ref(value, kind=UUID):
        return None if value is None else {kind: value}

    parameters = None if mode is None else {"array": [{"valueBytes": {"bytes": mode}}]}
    return "Event", {
        "uuid": "e",
        "timestampNanos": 5,
        "type": f"EVENT_{kind}",
        "subject": ref(src),
        "predicateObject": ref(dst),
        "predicateObject2": ref(dst2),
        "predicateObjectPath": ref(path, "string"),
        "predicateObject2Path": ref(path2, "string"),
        "name": ref(name, "string"),
        "parameters": parameters,
        "properties": {"map": properties},
    }


def write_logs(path, records):
    with open(path, "w") as f:
        for record, datum in records:
            datum = {"datum": {f"com.bbn.tc.schema.avro.cdm18.{record}": datum}}
            f.write(json.dumps(datum) + "\n")


def write_dataset(path, processes, files):
    path.mkdir()
    index = 0
    for table, uuids in (
        ("subject_node_table", processes),
        ("file_node_table", files),
        ("netflow_node_table", ["n"]),
    ):
        rows = ", ".join(f"('{uuid}', {index + i})" for i, uuid in enumerate(uuids))
        index += len(uuids)
        (path / table).mkdir()
        duckdb.sql(f"SELECT * FROM (VALUES {rows}) t(node_uuid, index_id)").write_parquet(
            str(path / table / "part-00000.parquet")
        )
    (path / "manifest.json").write_text(json.dumps({"tables": {}}))


def details(script, monkeypatch, tmp_path, dataset, records):
    monkeypatch.setattr(script.filelist, "get_filelist", lambda _: ["logs.json"])
    write_logs(tmp_path / "logs.json", records)
    write_dataset(tmp_path / "dataset", ["p", "q"], ["f", "g"])
    script.add_details(dataset, str(tmp_path), str(tmp_path / "dataset"))

    manifest = json.loads((tmp_path / "dataset" / "manifest.json").read_text())
    assert set(manifest["tables"]) == {"event_details_table", "process_details_table"}
    read = "SELECT * EXCLUDE (position, timestamp_rec) FROM read_parquet('{}') ORDER BY position"
    rows = duckdb.sql(read.format(tmp_path / "dataset/event_details_table/*.parquet")).fetchall()
    processes = duckdb.sql(
        f"FROM read_parquet('{tmp_path / 'dataset/process_details_table/*.parquet'}')"
    ).fetchall()
    return rows, processes


def test_cadets(script, monkeypatch, tmp_path):
    rows, processes = details(
        script,
        monkeypatch,
        tmp_path,
        "CADETS_E3",
        [
            subject("p", 10),
            subject("q", 11, parent="p"),
            file("f"),
            file("g"),
            file("pipe", "FILE_OBJECT_UNIX_SOCKET"),
            event("OPEN", "p", "f", path="/tmp/a", exec="sshd"),  # only names the entities
            event("READ", "p", "f"),
            event("READ", "p", "f"),  # repeated
            event("READ", "p", "pipe"),
            ("MemoryObject", {"uuid": "memory"}),
            event("WRITE", "p", "memory"),  # needs a node
            event("EXECUTE", "p", "f", exec="sh"),
            event("RENAME", "p", "f", "g", path="/tmp/a", path2="/tmp/b"),
            event("MODIFY_FILE_ATTRIBUTES", "p", "g", name="aue_chmod", mode="01ed"),
            event("MODIFY_FILE_ATTRIBUTES", "p", "f", name="aue_chmod", mode="01a4"),
            event("MODIFY_FILE_ATTRIBUTES", "p", "f", name="aue_chown"),
            event("CHANGE_PRINCIPAL", "p", "p", name="aue_setuid", arg_uid="0"),
            event("MPROTECT", "p", arg_mem_flags="['PROT_READ', 'PROT_EXEC']"),
            event("EXIT", "p", "p"),
        ],
    )
    assert rows == [
        ("read", 0, 2, None, "/tmp/a", None, 0),
        ("execve", 0, 2, None, "/tmp/a", None, 0),
        ("rename", 0, 2, 3, "/tmp/a", "/tmp/b", 0),
        ("chmod", 0, 3, None, "/tmp/b", None, 1),
        ("chmod", 0, 2, None, "/tmp/a", None, 0),
        ("set_uid", 0, None, None, None, None, 1),
        ("mprotect", 0, None, None, None, None, 1),
        ("exit", 0, None, None, None, None, 0),
    ]
    assert processes == [(0, 10, None), (1, 11, 10)]


def test_theia(script, monkeypatch, tmp_path):
    rows, processes = details(
        script,
        monkeypatch,
        tmp_path,
        "THEIA_E3",
        [
            subject("p", 0, tgid="10", ppid="1", path="/bin/sh"),
            file("f", "FILE_OBJECT_BLOCK", filename="/tmp/a"),
            event("MMAP", "p", "memory", "f", name="mmap", prot="PROT_READ"),
            event("MMAP", "p", "memory", name="mmap", prot="PROT_READ|PROT_EXEC"),
            event("MPROTECT", "p", "memory", name="mprotect", prot="PROT_READ"),
            event("WRITE", "p", "unknown"),
            event("UNLINK", "p", "f"),
        ],
    )
    assert rows == [
        ("load", 0, 2, None, "/tmp/a", None, 0),
        ("mmap", 0, None, None, None, None, 1),
        ("mprotect", 0, None, None, None, None, 0),
        ("remove", 0, 2, None, "/tmp/a", None, 0),
    ]
    assert processes == [(0, 10, 1)]


def test_order_of_files(script):
    files = script.log_files("THEIA_E3")
    assert files[:2] == ["ta1-theia-e3-official-1r.json", "ta1-theia-e3-official-1r.json.1"]
    assert files[-1] == "ta1-theia-e3-official-6r.json.12"
    assert script.log_files("CADETS_E3")[0] == "ta1-cadets-e3-official.json"
