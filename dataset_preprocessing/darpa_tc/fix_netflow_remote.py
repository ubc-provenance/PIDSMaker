"""Fixes the remote address and port of the netflows of a DARPA TC dataset, from its raw logs.

Version 1 of CLEARSCOPE_E3, CLEARSCOPE_E5 and TRACE_E3 on Hugging Face was exported from
databases built with scripts that stored the first two characters of the UUID of each netflow
as its remote address and port (`dst_addr`, `dst_port` of `netflow_node_table`), instead of its
`remoteAddress` and `remotePort` (https://github.com/ubc-provenance/orthrus/issues/24). This
script writes version 2 of such a dataset: a copy of it where only these two columns change,
read from the `NetFlowObject` records of the raw logs. Everything else (rows, their order,
`index_id`, events, other tables) is kept as is, so that results only change because of the fix.

The raw logs are the files of the dataset in the DARPA TC release: JSON (`*.json*`, or the
`*.json.tar.gz` archives, read without extracting them) or Avro (`*.bin`, `*.bin.gz`, read with
`fastavro`: `pip install fastavro`). Every netflow of the dataset must be in the logs, with the
same local address and port: the script checks it, and stops otherwise.

The UUIDs of some systems are counters (ClearScope: `00000000-0000-0000-0000-00000000427B`), so
one UUID can name several netflows in the logs (other device, restart of the recorder). The
dataset scripts kept the last record of each UUID, in the order in which they read the files
(not sorted). For each netflow of the dataset, the script therefore takes the records of its UUID
whose local address and port are the ones of the dataset, and stops if they do not all have the
same remote address and port.

    python dataset_preprocessing/darpa_tc/fix_netflow_remote.py \\
        --dataset_dir ~/.cache/pidsmaker/datasets/clearscope_e3 \\
        --raw /data/clearscope_e3/*.json.tar.gz --out /tmp/clearscope_e3
"""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

NETFLOW_TABLE = "netflow_node_table"
MARKER = b'NetFlowObject":{'
VERSION_NOTE = (
    "netflow_node_table: dst_addr and dst_port are the remoteAddress and remotePort of the "
    "netflows in the raw logs (version 1 had the first two characters of node_uuid)"
)


def log(msg):
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


# --------------------------------------------------------------------------------------------
# Raw logs


def _value(v):
    """A value of a CDM record as it is stored in the datasets: unions ({"string": x},
    {"int": n}) unwrapped, integers as strings, null as None."""
    if isinstance(v, dict):
        v = next(iter(v.values()), None) if len(v) == 1 else None
    if v is None:
        return None
    return str(v)


def netflow_values(record):
    """(uuid, (local_address, local_port, remote_address, remote_port)) of a NetFlowObject."""
    if isinstance(record.get("uuid"), bytes):  # Avro: the UUID is 16 bytes (CDM `UUID` fixed)
        u = record["uuid"].hex().upper()
        uuid = f"{u[:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:]}"
    else:
        uuid = record["uuid"]
    return uuid, tuple(
        _value(record.get(k)) for k in ("localAddress", "localPort", "remoteAddress", "remotePort")
    )


def _json_lines(path):
    """Lines of a JSON log (or of the files of a .tar.gz of logs) that contain a NetFlowObject,
    filtered with grep when it is available (much faster than Python on large logs)."""
    tar = path.endswith((".tar.gz", ".tgz"))
    grep = shutil.which("grep")
    if grep and (not tar or shutil.which("tar")):
        if tar:
            unzip = ["--use-compress-program=pigz"] if shutil.which("pigz") else ["-z"]
            src = subprocess.Popen(["tar", "-xO", *unzip, "-f", path], stdout=subprocess.PIPE)
            proc = subprocess.Popen([grep, "-F", MARKER.decode()], stdin=src.stdout, stdout=subprocess.PIPE)
            src.stdout.close()
        else:
            cat = ["zcat", path] if path.endswith(".gz") else None
            if cat:
                src = subprocess.Popen(cat, stdout=subprocess.PIPE)
                proc = subprocess.Popen([grep, "-F", MARKER.decode()], stdin=src.stdout, stdout=subprocess.PIPE)
                src.stdout.close()
            else:
                src, proc = None, subprocess.Popen([grep, "-F", MARKER.decode(), path], stdout=subprocess.PIPE)
        yield from proc.stdout
        proc.wait()
        if src is not None:
            src.wait()
            if src.returncode:
                raise RuntimeError(f"{path}: cannot read it (exit code {src.returncode})")
        if proc.returncode not in (0, 1):  # 1: no line found
            raise RuntimeError(f"{path}: grep failed (exit code {proc.returncode})")
        return
    if tar:
        with tarfile.open(path, "r|gz") as t:
            for member in t:
                if member.isfile():
                    yield from (line for line in t.extractfile(member) if MARKER in line)
        return
    with (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")) as f:
        yield from (line for line in f if MARKER in line)


def add_record(flows, uuid, values):
    """Adds a record to {uuid: [values, ...]}: the distinct records of each UUID, in order."""
    records = flows.get(uuid)
    if records is None:
        flows[uuid] = [values]
    elif values not in records:
        records.append(values)


_DECODER = json.JSONDecoder()


def json_records(line):
    """The JSON records of a line of a log. A line can hold several records: in a .tar.gz, a
    file that does not end with a newline runs into the next one (TRACE_E3)."""
    try:
        yield json.loads(line)
        return
    except json.JSONDecodeError:
        pass
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    pos = 0
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text):
            return
        record, pos = _DECODER.raw_decode(text, pos)
        yield record


def read_json_log(path):
    """{uuid: [values, ...]} of the netflows of a JSON log, and the number of records read."""
    flows, n = {}, 0
    for line in _json_lines(path):
        for record in json_records(line):
            for key, value in record.get("datum", {}).items():
                if key.endswith(".NetFlowObject"):
                    add_record(flows, *netflow_values(value))
                    n += 1
    return flows, n


def read_avro_log(path, schema_path=None):
    """{uuid: [values, ...]} of the netflows of an Avro log (an Avro container file, or a
    sequence of records of the schema `schema_path` without header), and the number of records
    read."""
    import fastavro

    flows, n = {}, 0
    with (gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")) as f:
        container = f.read(4) == b"Obj\x01"
        f.seek(0)
        if container:
            records = fastavro.reader(f, return_record_name=True)
        else:
            if not schema_path:
                raise ValueError(f"{path} has no Avro header: give the schema with --avro_schema")
            schema = fastavro.parse_schema(json.load(open(schema_path)))

            def records_without_header():
                while True:
                    try:
                        yield fastavro.schemaless_reader(f, schema, return_record_name=True)
                    except EOFError:
                        return

            records = records_without_header()
        for record in records:
            datum = record["datum"]
            if isinstance(datum, tuple) and datum[0].endswith(".NetFlowObject"):
                add_record(flows, *netflow_values(datum[1]))
                n += 1
    return flows, n


def read_log(path, schema_path=None):
    name = os.path.basename(path)
    if ".bin" in name:
        return read_avro_log(path, schema_path)
    return read_json_log(path)


def log_order_key(path):
    """Files in the order of the release: `x.json`, `x.json.1`, `x.json.2`, ... and
    `x.bin.gz`, `x.bin.1.gz`, ...: the order of the records of a UUID in the statistics."""
    name = os.path.basename(path)
    parts = []
    for p in name.replace(".gz", "").replace(".tar", "").split("."):
        parts.append((0, int(p), "") if p.isdigit() else (1, 0, p))
    base = [p for p in parts if p[0] == 1]
    nums = [p[1] for p in parts if p[0] == 0]
    return base, nums


def read_logs(paths, schema_path=None, workers=8):
    """{uuid: [values, ...]} of the netflows of all the logs (the distinct records of each UUID),
    and the number of records read."""
    paths = sorted(paths, key=log_order_key)
    flows, total = {}, 0

    def merge(path, result):
        nonlocal total
        part, n = result
        if not flows:
            flows.update(part)
        else:
            for uuid, records in part.items():
                for values in records:
                    add_record(flows, uuid, values)
        total += n
        log(f"{os.path.basename(path)}: {n:,} netflow records ({len(flows):,} UUIDs so far)")

    if workers <= 1 or len(paths) == 1:
        for p in paths:
            merge(p, read_log(p, schema_path))
        return flows, total
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        futures = [pool.submit(read_log, p, schema_path) for p in paths]
        for path, future in zip(paths, futures):
            merge(path, future.result())
    return flows, total


# --------------------------------------------------------------------------------------------
# Dataset


def resolve(records, local):
    """The remote (address, port) of the netflow of the dataset whose local (address, port) is
    `local`, among the records of its UUID: (remote, None), or (None, reason) when there is no
    record of this UUID ("missing"), none with this local address and port ("local_mismatch"),
    or several with other remote addresses or ports ("ambiguous")."""
    if not records:
        return None, "missing"
    remotes = list(dict.fromkeys((ra, rp) for la, lp, ra, rp in records if (la, lp) == local))
    if not remotes:
        return None, "local_mismatch"
    if len(remotes) > 1:
        return None, "ambiguous"
    return remotes[0], None


def fix_dataset(dataset_dir, flows, out, version=2, max_mismatch=0.0):
    """Writes to `out` a copy of the dataset of `dataset_dir` whose netflows have the remote
    address and port of their records in `flows` ({uuid: [values, ...]}, see `resolve`).
    Returns statistics."""
    import duckdb
    import pyarrow as pa

    manifest = json.load(open(os.path.join(dataset_dir, "manifest.json")))
    info = manifest["tables"][NETFLOW_TABLE]
    files = [os.path.join(dataset_dir, NETFLOW_TABLE, f) for f in info["files"]]
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    table = con.sql(f"SELECT * FROM read_parquet({files!r})").to_arrow_table()
    if table.num_rows != info["num_rows"]:
        raise RuntimeError(f"{NETFLOW_TABLE}: {table.num_rows} rows, the manifest says {info['num_rows']}")

    uuids = table.column("node_uuid").to_pylist()
    src_addr = table.column("src_addr").to_pylist()
    src_port = table.column("src_port").to_pylist()
    old_addr = table.column("dst_addr").to_pylist()
    old_port = table.column("dst_port").to_pylist()
    new_addr, new_port = [], []
    problems = ("missing", "local_mismatch", "ambiguous")
    stats = {"rows": len(uuids), **{p: 0 for p in problems}, "changed": 0, "remote_null": 0,
             "uuids_with_several_records": 0, **{f"examples_{p}": [] for p in problems}}
    for uuid, sa, sp, oa, op in zip(uuids, src_addr, src_port, old_addr, old_port):
        records = flows.get(uuid)
        stats["uuids_with_several_records"] += records is not None and len(records) > 1
        remote, problem = resolve(records, (sa, sp))
        if problem:
            stats[problem] += 1
            if len(stats[f"examples_{problem}"]) < 5:
                stats[f"examples_{problem}"].append([uuid, [sa, sp], records])
            remote = (None, None)  # only kept with --max_mismatch
        ra, rp = remote
        stats["remote_null"] += ra is None
        stats["changed"] += (ra, rp) != (oa, op)
        new_addr.append(ra)
        new_port.append(rp)

    bad = sum(stats[p] for p in problems)
    if bad > max_mismatch * len(uuids):
        raise RuntimeError(
            f"The raw logs do not match the dataset: {stats['missing']:,} of its {len(uuids):,} "
            f"netflows are not in the logs (e.g. {[e[0] for e in stats['examples_missing']]}), "
            f"{stats['local_mismatch']:,} have another local address or port "
            f"(e.g. {stats['examples_local_mismatch']}), {stats['ambiguous']:,} have records with "
            f"this local address and port but other remote ones (e.g. {stats['examples_ambiguous']})"
        )

    tmp = f"{out}.tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    # Every other file is copied as is
    shutil.copytree(dataset_dir, tmp, ignore=shutil.ignore_patterns(".cache", ".pinned_version", NETFLOW_TABLE))
    os.makedirs(os.path.join(tmp, NETFLOW_TABLE))
    i = table.schema.get_field_index("dst_addr")
    table = table.set_column(i, "dst_addr", pa.array(new_addr, pa.string()))
    i = table.schema.get_field_index("dst_port")
    table = table.set_column(i, "dst_port", pa.array(new_port, pa.string()))
    con.register("fixed", table)
    part = os.path.join(tmp, NETFLOW_TABLE, "part-00000.parquet")
    con.execute(f"COPY (SELECT * FROM fixed) TO '{part}' (FORMAT parquet, COMPRESSION zstd)")

    # Checks: same rows in the same order, only dst_addr and dst_port differ
    check = con.sql(f"SELECT * FROM read_parquet('{part}')").to_arrow_table()
    if check.schema != table.schema or check.num_rows != table.num_rows:
        raise RuntimeError("The fixed table has another schema or number of rows")
    original = con.sql(f"SELECT * FROM read_parquet({files!r})").to_arrow_table()
    for name in check.column_names:
        expected = table.column(name) if name in ("dst_addr", "dst_port") else original.column(name)
        if not check.column(name).equals(expected):
            raise RuntimeError(f"The fixed table differs in column {name}")

    manifest["tables"][NETFLOW_TABLE]["files"] = ["part-00000.parquet"]
    manifest["version"] = version
    manifest.setdefault("changes", {})[str(version)] = VERSION_NOTE
    manifest["fixed_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists")
    os.rename(tmp, out)
    stats["remote_values"] = con.execute(
        f"SELECT dst_addr, dst_port, count(*) c FROM read_parquet('{os.path.join(out, NETFLOW_TABLE, 'part-00000.parquet')}') "
        "GROUP BY ALL ORDER BY c DESC LIMIT 10"
    ).fetchall()
    stats["distinct_remote_addr"] = con.execute(
        f"SELECT count(DISTINCT dst_addr) FROM read_parquet('{os.path.join(out, NETFLOW_TABLE, 'part-00000.parquet')}')"
    ).fetchone()[0]
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset_dir", required=True, help="The dataset to fix (its folder)")
    ap.add_argument("--raw", nargs="+", required=True, help="The raw logs of the dataset (files)")
    ap.add_argument("--out", required=True, help="Folder of the fixed dataset (must not exist)")
    ap.add_argument("--version", type=int, default=2, help="Version of the fixed dataset")
    ap.add_argument("--avro_schema", default=None,
                    help="TCCDMDatum.avsc, for Avro logs without header")
    ap.add_argument("--workers", type=int, default=8, help="Logs read at the same time")
    ap.add_argument("--max_mismatch", type=float, default=0.0,
                    help="Fraction of netflows allowed to be missing from the logs, to differ in "
                    "local address and port or to be ambiguous (default: none); their remote "
                    "address and port become NULL")
    ap.add_argument("--stats", default=None, help="Writes the statistics to this JSON file")
    args = ap.parse_args(argv)

    start = time.time()
    if os.path.exists(args.out):
        ap.error(f"{args.out} exists")
    flows, n = read_logs(args.raw, args.avro_schema, args.workers)
    log(f"{n:,} netflow records, {len(flows):,} UUIDs in {len(args.raw)} logs")
    stats = fix_dataset(args.dataset_dir, flows, args.out, args.version, args.max_mismatch)
    stats.update(raw_records=n, raw_uuids=len(flows), raw_files=sorted(map(os.path.basename, args.raw)),
                 seconds=round(time.time() - start))
    log(json.dumps(stats, indent=1, default=str))
    if args.stats:
        with open(args.stats, "w") as f:
            json.dump(stats, f, indent=1, default=str)
    log(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
