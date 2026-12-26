"""dataset_preprocessing/darpa_tc/fix_netflow_remote.py: the remote address and port of the
netflows of a dataset, from raw logs (JSON, JSON in .tar.gz, Avro)."""

import gzip
import importlib.util
import io
import json
import os
import tarfile

import pytest

pytestmark = pytest.mark.no_database

duckdb = pytest.importorskip("duckdb")

# The tool is in the repository, not in the package: CI tests an installed wheel, whose
# ROOT_PROJECT_PATH (pidsmaker/resources/) has no dataset_preprocessing/
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "fix_netflow_remote",
    os.path.join(REPO, "dataset_preprocessing", "darpa_tc", "fix_netflow_remote.py"),
)
fix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix)

# (uuid, local address, local port, remote address, remote port) in the raw logs
FLOWS = [
    ("00000000-0000-0000-0000-000000000001", "10.0.0.1", 1001, "93.184.216.34", 443),
    ("00000000-0000-0000-0000-000000000002", "<UNNAMED fd:5>", -1, "1.2.3.4", 80),
    ("00000000-0000-0000-0000-000000000003", "::ffff:10.0.0.3", 1003, None, None),
]


def write_dataset(path):
    """A dataset of version 1: the dst of each netflow is the first two characters of its UUID
    (NULL when the netflow has no remote address)."""
    os.makedirs(os.path.join(path, "netflow_node_table"))
    os.makedirs(os.path.join(path, "event_table"))
    con = duckdb.connect()
    rows = ", ".join(
        f"('{u}', 'h{i}', '{la}', '{lp}', {'NULL' if ra is None else repr(u[0])}, "
        f"{'NULL' if ra is None else repr(u[1])}, {i})"
        for i, (u, la, lp, ra, rp) in enumerate(reversed(FLOWS))  # not sorted by UUID
    )
    con.execute(
        "CREATE TABLE n (node_uuid VARCHAR, hash_id VARCHAR, src_addr VARCHAR, src_port VARCHAR, "
        f"dst_addr VARCHAR, dst_port VARCHAR, index_id BIGINT); INSERT INTO n VALUES {rows}"
    )
    con.execute(f"COPY n TO '{path}/netflow_node_table/part-00000.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT 1 AS x) TO '{path}/event_table/part-00000.parquet' (FORMAT parquet)")
    manifest = {
        "format_version": 1, "database": "clearscope_e3", "source": "postgres",
        "tables": {
            "netflow_node_table": {"files": ["part-00000.parquet"], "num_rows": len(FLOWS)},
            "event_table": {"files": ["part-00000.parquet"], "num_rows": 1},
        },
    }  # fmt: skip
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump(manifest, f)


def json_lines(cdm, unions):
    """Log lines of the netflows (CDM18: plain values, CDM20: unions) and an event."""
    lines = []
    for u, la, lp, ra, rp in FLOWS:
        if unions:
            rec = {"uuid": u, "localAddress": {"string": la}, "localPort": {"int": lp},
                   "remoteAddress": None if ra is None else {"string": ra},
                   "remotePort": None if rp is None else {"int": rp}}  # fmt: skip
        else:
            rec = {"uuid": u, "localAddress": la, "localPort": lp, "remoteAddress": ra, "remotePort": rp}
        lines.append(json.dumps({"datum": {f"com.bbn.tc.schema.avro.{cdm}.NetFlowObject": rec}}, separators=(",", ":")))
        lines.append(json.dumps({"datum": {f"com.bbn.tc.schema.avro.{cdm}.Event": {"uuid": "e", "type": "EVENT_READ"}}}, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def read_fixed(path):
    con = duckdb.connect()
    return con.execute(
        f"SELECT node_uuid, src_addr, src_port, dst_addr, dst_port, index_id "
        f"FROM '{path}/netflow_node_table/part-00000.parquet'"
    ).fetchall()


def check_fixed(out, original):
    rows = read_fixed(out)
    # Same rows in the same order; only dst changes
    assert [(r[0], r[1], r[2], r[5]) for r in rows] == [(r[0], r[1], r[2], r[5]) for r in read_fixed(original)]
    by_uuid = {r[0]: (r[3], r[4]) for r in rows}
    for u, la, lp, ra, rp in FLOWS:
        assert by_uuid[u] == (ra, None if rp is None else str(rp))
    manifest = json.load(open(os.path.join(out, "manifest.json")))
    assert manifest["version"] == 2 and "2" in manifest["changes"]
    assert manifest["tables"]["event_table"] == json.load(open(os.path.join(original, "manifest.json")))["tables"]["event_table"]
    with open(os.path.join(out, "event_table", "part-00000.parquet"), "rb") as a, open(
        os.path.join(original, "event_table", "part-00000.parquet"), "rb"
    ) as b:
        assert a.read() == b.read()


@pytest.mark.parametrize("kind", ["json", "json_gz", "tar_gz"])
def test_fix_from_json(tmp_path, kind):
    original = str(tmp_path / "v1")
    write_dataset(original)
    log = tmp_path / "ta1-clearscope-e3-official.json"
    text = json_lines("cdm18", unions=False)
    if kind == "json":
        log.write_text(text)
    elif kind == "json_gz":
        log = tmp_path / "ta1-clearscope-e3-official.json.gz"
        log.write_bytes(gzip.compress(text.encode()))
    else:
        data = text.encode()
        tar_path = tmp_path / "ta1-clearscope-e3-official.json.tar.gz"
        with tarfile.open(tar_path, "w:gz") as t:
            info = tarfile.TarInfo("ta1-clearscope-e3-official.json")
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        log = tar_path
    out = str(tmp_path / "v2")
    assert fix.main(["--dataset_dir", original, "--raw", str(log), "--out", out, "--workers", "1"]) == 0
    check_fixed(out, original)


def test_files_without_final_newline_in_a_tar(tmp_path):
    """In a .tar.gz, a log that does not end with a newline runs into the next one: the netflow
    on its last line is read too."""
    original = str(tmp_path / "v1")
    write_dataset(original)
    lines = json_lines("cdm18", unions=False).splitlines()  # netflow, event, netflow, ...
    first = "\n".join(lines[:3])  # ends with the second netflow, without newline
    second = "\n".join(lines[3:]) + "\n"
    tar_path = tmp_path / "ta1-trace-e3-official.json.tar.gz"
    with tarfile.open(tar_path, "w:gz") as t:
        for name, text in (("x.json", first), ("x.json.1", second)):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    out = str(tmp_path / "v2")
    assert fix.main(["--dataset_dir", original, "--raw", str(tar_path), "--out", out, "--workers", "1"]) == 0
    check_fixed(out, original)
    two = b'{"datum":{"a":1}}{"datum":{"b":2}}\n'
    assert list(fix.json_records(two)) == [{"datum": {"a": 1}}, {"datum": {"b": 2}}]


def test_fix_from_json_with_unions(tmp_path):
    original = str(tmp_path / "v1")
    write_dataset(original)
    log = tmp_path / "ta1-clearscope-1-e5-official-1.json"
    log.write_text(json_lines("cdm20", unions=True))
    out = str(tmp_path / "v2")
    fix.main(["--dataset_dir", original, "--raw", str(log), "--out", out, "--workers", "1"])
    check_fixed(out, original)


def test_fix_from_avro(tmp_path):
    fastavro = pytest.importorskip("fastavro")
    ns = "com.bbn.tc.schema.avro.cdm20"
    schema = {
        "type": "record", "name": "TCCDMDatum", "namespace": ns,
        "fields": [{"name": "datum", "type": [
            {"type": "record", "name": "NetFlowObject", "fields": [
                {"name": "uuid", "type": {"type": "fixed", "name": "UUID", "size": 16}},
                {"name": "localAddress", "type": ["null", "string"]},
                {"name": "localPort", "type": ["null", "int"]},
                {"name": "remoteAddress", "type": ["null", "string"]},
                {"name": "remotePort", "type": ["null", "int"]},
            ]},
            {"type": "record", "name": "Event", "fields": [{"name": "type", "type": "string"}]},
        ]}],
    }  # fmt: skip
    records = []
    for u, la, lp, ra, rp in FLOWS:
        records.append({"datum": (f"{ns}.NetFlowObject", {
            "uuid": bytes.fromhex(u.replace("-", "")), "localAddress": la, "localPort": lp,
            "remoteAddress": ra, "remotePort": rp})})  # fmt: skip
        records.append({"datum": (f"{ns}.Event", {"type": "EVENT_READ"})})
    original = str(tmp_path / "v1")
    write_dataset(original)
    log = tmp_path / "ta1-clearscope-1-e5-official-1.bin.gz"
    buf = io.BytesIO()
    fastavro.writer(buf, fastavro.parse_schema(schema), records)
    log.write_bytes(gzip.compress(buf.getvalue()))
    out = str(tmp_path / "v2")
    fix.main(["--dataset_dir", original, "--raw", str(log), "--out", out, "--workers", "1"])
    check_fixed(out, original)


def test_logs_of_another_dataset_are_refused(tmp_path):
    original = str(tmp_path / "v1")
    write_dataset(original)
    log = tmp_path / "other.json"
    lines = json_lines("cdm18", unions=False).replace('"10.0.0.1"', '"10.9.9.9"')
    log.write_text(lines)
    with pytest.raises(RuntimeError, match="1 have another local address"):
        fix.main(["--dataset_dir", original, "--raw", str(log), "--out", str(tmp_path / "v2"), "--workers", "1"])
    log.write_text(json_lines("cdm18", unions=False).split("\n", 2)[2])  # first netflow missing
    with pytest.raises(RuntimeError, match="1 of its 3 netflows are not in the logs"):
        fix.main(["--dataset_dir", original, "--raw", str(log), "--out", str(tmp_path / "v2"), "--workers", "1"])
    assert not os.path.exists(tmp_path / "v2")


def test_log_order():
    names = ["x.json.10", "x.json", "x.json.2", "x.json.1", "y.bin.1.gz", "y.bin.gz", "y.bin.10.gz"]
    assert sorted(names, key=fix.log_order_key) == [
        "x.json", "x.json.1", "x.json.2", "x.json.10", "y.bin.gz", "y.bin.1.gz", "y.bin.10.gz",
    ]  # fmt: skip


def test_resolve():
    a = ("10.0.0.1", "1001", "1.1.1.1", "80")
    b = ("10.0.0.2", "1002", "2.2.2.2", "443")
    assert fix.resolve(None, ("10.0.0.1", "1001")) == (None, "missing")
    assert fix.resolve([a], ("10.0.0.9", "1001")) == (None, "local_mismatch")
    assert fix.resolve([a, b], ("10.0.0.2", "1002")) == (("2.2.2.2", "443"), None)
    assert fix.resolve([a, b, a], ("10.0.0.1", "1001")) == (("1.1.1.1", "80"), None)
    c = ("10.0.0.1", "1001", "3.3.3.3", "80")
    assert fix.resolve([a, c], ("10.0.0.1", "1001")) == (None, "ambiguous")


def test_uuid_of_several_netflows(tmp_path):
    """A UUID that names other netflows in other logs (ClearScope counters): the record with the
    local address and port of the dataset is used, and records that only differ in remote
    address are refused."""
    original = str(tmp_path / "v1")
    write_dataset(original)
    u = FLOWS[0][0]
    other = json.dumps({"datum": {"com.bbn.tc.schema.avro.cdm18.NetFlowObject": {
        "uuid": u, "localAddress": "10.7.7.7", "localPort": 7, "remoteAddress": "7.7.7.7",
        "remotePort": 7}}}, separators=(",", ":"))  # fmt: skip
    (tmp_path / "x.json").write_text(json_lines("cdm18", unions=False))
    (tmp_path / "x.json.1").write_text(other + "\n")  # read last
    out = str(tmp_path / "v2")
    assert fix.main(["--dataset_dir", original, "--raw", str(tmp_path / "x.json"), str(tmp_path / "x.json.1"),
                     "--out", out, "--workers", "1", "--stats", str(tmp_path / "s.json")]) == 0  # fmt: skip
    check_fixed(out, original)
    assert json.load(open(tmp_path / "s.json"))["uuids_with_several_records"] == 1

    same_local = other.replace('"10.7.7.7","localPort":7', '"10.0.0.1","localPort":1001')
    (tmp_path / "x.json.1").write_text(same_local + "\n")
    with pytest.raises(RuntimeError, match="1 have records with this local address and port but other remote"):
        fix.main(["--dataset_dir", original, "--raw", str(tmp_path / "x.json"), str(tmp_path / "x.json.1"),
                  "--out", str(tmp_path / "v2b"), "--workers", "1"])  # fmt: skip
