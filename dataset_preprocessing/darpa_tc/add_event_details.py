"""Adds the details of events read by CAPTAIN to a DARPA TC E3 dataset.

The published datasets miss information used by CAPTAIN (`training.captain.event_details`), read
here from the JSON logs and written to two new tables. The other tables are not modified.

`event_details_table` has one row per event replayed by CAPTAIN, in the order of the logs:

    position      -- order of the event in the logs
    timestamp_rec
    type          -- read, write, load, execve, create, clone, remove, rename, chmod, set_uid,
                  -- mprotect, mmap or exit
    subject_id, object_id, object2_id  -- `index_id` of the nodes, null if there is none
    object_name, object2_name          -- names of the objects at the time of the event
    risky         -- 1 if the event makes memory or a file executable, or switches to root

`process_details_table` has the identifiers of processes (`training.captain.process_ids`): index_id,
pid, ppid.

As the parsers of CAPTAIN (`parse/cdm18/standard_data-*.py`), events on unknown entities are
skipped, as well as those with the same type, subject and object as the previous one.

    python dataset_preprocessing/darpa_tc/add_event_details.py CADETS_E3 --raw_dir /data/ \\
        [--datasets_dir DIR]
"""

import argparse
import json
import os
import re
import shutil

import duckdb
from tqdm import tqdm

from pidsmaker.config.config import DATASET_DEFAULT_CONFIG
from pidsmaker.utils.database import DEFAULT_DATASETS_DIR
from pidsmaker.utils.dataset_writer import BIGINT, SMALLINT, VARCHAR, TableSpec, TableWriter

try:
    from . import filelist
except ImportError:  # run as a script
    import filelist

EVENT_DETAILS = TableSpec(
    "event_details_table",
    [
        ("position", BIGINT),
        ("timestamp_rec", BIGINT),
        ("type", VARCHAR),
        ("subject_id", BIGINT),
        ("object_id", BIGINT),
        ("object2_id", BIGINT),
        ("object_name", VARCHAR),
        ("object2_name", VARCHAR),
        ("risky", SMALLINT),
    ],
    not_null=("position", "timestamp_rec", "type", "subject_id", "risky"),
)
PROCESS_DETAILS = TableSpec(
    "process_details_table",
    [("index_id", BIGINT), ("pid", BIGINT), ("ppid", BIGINT)],
    not_null=("index_id", "pid"),
)

PROCESS, FILE, NETFLOW, MEMORY = "process", "file", "netflow", "memory"

TYPES = {
    "EVENT_READ": "read",
    "EVENT_RECVMSG": "read",
    "EVENT_RECVFROM": "read",
    "EVENT_READ_SOCKET_PARAMS": "read",
    "EVENT_WRITE": "write",
    "EVENT_SENDMSG": "write",
    "EVENT_SENDTO": "write",
    "EVENT_WRITE_SOCKET_PARAMS": "write",
    "EVENT_EXECUTE": "execve",
    "EVENT_MMAP": "load",
    "EVENT_CREATE_OBJECT": "create",
    "EVENT_CLONE": "clone",
    "EVENT_FORK": "clone",
    "EVENT_UNLINK": "remove",
    "EVENT_RENAME": "rename",
    "EVENT_MODIFY_FILE_ATTRIBUTES": "chmod",
    "EVENT_CHANGE_PRINCIPAL": "set_uid",
    "EVENT_MPROTECT": "mprotect",
    "EVENT_EXIT": "exit",
}
EXECUTE_PERMISSIONS = 0o111


def value_of(field):
    """Value of a nullable field: null or {type: value}."""
    return next(iter(field.values())) if isinstance(field, dict) else field


class Parser:
    """Entities known at a point of the logs: {uuid: (kind, name)}."""

    def __init__(self):
        self.nodes = {}
        self.processes = {}  # {uuid: (pid, ppid)}

    def kind(self, uuid):
        node = self.nodes.get(uuid)
        return node and node[0]

    def add_process(self, uuid, name, pid, ppid):
        self.nodes[uuid] = (PROCESS, name)
        self.processes[uuid] = (pid, ppid)

    def on_host(self):
        pass


class CadetsParser(Parser):
    """Names are given by the events: executable of the subject, and paths of the objects."""

    def on_host(self):
        self.nodes = {}

    def on_subject(self, datum):
        if datum["type"] == "SUBJECT_PROCESS":
            parent = value_of(datum["parentSubject"])
            ppid = self.processes[parent][0] if parent else None
            self.add_process(datum["uuid"], None, datum["cid"], ppid)

    def on_object(self, datum, record):
        if record == "FileObject" and datum["type"] == "FILE_OBJECT_FILE":
            path = datum["baseObject"]["properties"]["map"].get("path")
            self.nodes[datum["uuid"]] = (FILE, path)
        elif record == "NetFlowObject":
            self.nodes[datum["uuid"]] = (NETFLOW, datum["remoteAddress"])
        elif record == "MemoryObject":
            self.nodes[datum["uuid"]] = (MEMORY, None)

    def rename(self, uuid, name, kind):
        if name is not None and self.kind(uuid) == kind:
            self.nodes[uuid] = (kind, name)

    def on_event(self, datum):
        """(type, subject, object, second object, risky) of an event, or None if it is skipped."""
        subject, obj, obj2 = (
            value_of(datum[f]) for f in ("subject", "predicateObject", "predicateObject2")
        )
        properties = datum["properties"]["map"]
        self.rename(obj, value_of(datum["predicateObjectPath"]), FILE)
        self.rename(obj2, value_of(datum["predicateObject2Path"]), FILE)
        self.rename(subject, properties.get("exec"), PROCESS)  # seen in clones

        event_type, call = TYPES.get(datum["type"]), value_of(datum["name"])
        risky = False
        if event_type is None or self.kind(subject) != PROCESS:
            return None
        if event_type == "set_uid":
            if call != "aue_setuid":
                return None
            obj, risky = None, int(properties["arg_uid"]) == 0
        elif event_type == "exit":
            obj = None
        elif event_type == "mprotect":
            risky = "PROT_EXEC" in properties["arg_mem_flags"]
        elif self.kind(obj) in (None, MEMORY):  # the other types need a node
            return None
        elif event_type == "chmod":
            if call != "aue_chmod":
                return None
            mode = value_of(datum["parameters"])[0]["valueBytes"]["bytes"]
            risky = bool(int(mode, 16) & EXECUTE_PERMISSIONS)
        elif event_type == "create" and call in ("aue_socketpair", "aue_mkdirat"):
            return None
        elif event_type == "rename" and self.kind(obj2) in (None, MEMORY):
            return None
        elif event_type == "load" and self.kind(obj) != FILE:
            return None
        return event_type, subject, obj, obj2, risky


class TheiaParser(Parser):
    """Names are those of the records of entities."""

    def on_subject(self, datum):
        if datum["type"] == "SUBJECT_PROCESS":
            properties = datum["properties"]["map"]
            ppid = properties.get("ppid")
            self.add_process(
                datum["uuid"],
                properties.get("path"),
                int(properties["tgid"]),
                int(ppid) if ppid else None,
            )

    def on_object(self, datum, record):
        if record == "FileObject":
            path = datum["baseObject"]["properties"]["map"].get("filename")
            self.nodes[datum["uuid"]] = (FILE, path)
        elif record == "NetFlowObject":
            self.nodes[datum["uuid"]] = (NETFLOW, datum["remoteAddress"])

    def on_event(self, datum):
        subject, obj, obj2 = (
            value_of(datum[f]) for f in ("subject", "predicateObject", "predicateObject2")
        )
        properties = datum["properties"]["map"]
        event_type, call = TYPES.get(datum["type"]), value_of(datum["name"])
        if event_type is None or self.kind(subject) is None:
            return None
        if event_type in ("load", "mprotect"):
            if call != ("mmap" if event_type == "load" else "mprotect"):
                return None
            if event_type == "load":
                for mapped in (obj, obj2):
                    if self.kind(mapped) == FILE:
                        return event_type, subject, mapped, None, False
                event_type = "mmap"
            return event_type, subject, None, None, "PROT_EXEC" in properties["prot"].split("|")
        if self.kind(obj) is None or (event_type == "execve" and self.kind(obj) != FILE):
            return None
        if event_type == "chmod" and call != "chmod":
            return None
        # The mode of chmod is not used by CAPTAIN on THEIA
        return event_type, subject, obj, None, False


PARSERS = {"CADETS_E3": CadetsParser, "THEIA_E3": TheiaParser}


def log_files(dataset):
    """Files of the logs in chronological order: `x.json`, `x.json.1`, `x.json.2`..."""
    files = filelist.get_filelist(dataset)
    if dataset == "CADETS_E3":
        return files  # already ordered: x.json is before x-1.json
    return sorted(files, key=lambda f: [int(p) if p.isdigit() else p for p in re.split(r"\.", f)])


def find_file(raw_dir, name):
    """Path of a file, in `raw_dir` or in the folder of its archive."""
    for folder in ("", re.sub(r"\.\d+$", "", name)):
        path = os.path.join(raw_dir, folder, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(f"{name} not found in {raw_dir}")


def events(parser, paths):
    """(timestamp, type, subject, object, second object, risky) of the events, in order."""
    last = None
    for path in paths:
        with open(path) as f:
            for line in tqdm(f, desc=os.path.basename(path), mininterval=30):
                (record, datum), *_ = json.loads(line)["datum"].items()
                record = record.rsplit(".", 1)[-1]
                if record == "Event":
                    event = parser.on_event(datum)
                    if event is not None and event[:3] != last:
                        last = event[:3]
                        yield datum["timestampNanos"], *event
                elif record == "Subject":
                    parser.on_subject(datum)
                elif record.endswith("Object"):
                    parser.on_object(datum, record)
                elif record == "Host":
                    parser.on_host()


def read_index_ids(dataset_dir):
    index_ids = {}
    for table in ("subject_node_table", "file_node_table", "netflow_node_table"):
        files = os.path.join(dataset_dir, table, "*.parquet")
        index_ids.update(
            duckdb.execute(
                "SELECT node_uuid, index_id::BIGINT FROM read_parquet(?)", [files]
            ).fetchall()
        )
    return index_ids


def add_details(dataset, raw_dir, dataset_dir):
    index_ids = read_index_ids(dataset_dir)
    parser = PARSERS[dataset]()
    paths = [find_file(raw_dir, name) for name in log_files(dataset)]

    specs = (EVENT_DETAILS, PROCESS_DETAILS)
    file_name = "part-00000.parquet"
    staging = {spec.name: os.path.join(dataset_dir, spec.name + ".tmp") for spec in specs}
    for folder in staging.values():
        shutil.rmtree(folder, ignore_errors=True)
    writers = {
        spec.name: TableWriter(spec, os.path.join(staging[spec.name], file_name)) for spec in specs
    }

    skipped = 0
    writer = writers[EVENT_DETAILS.name]
    for position, (time, event_type, *nodes, risky) in enumerate(events(parser, paths)):
        # Memory objects are not nodes
        nodes = [node if parser.kind(node) not in (None, MEMORY) else None for node in nodes]
        ids = [index_ids.get(node) for node in nodes]
        if any(i is None and node is not None for i, node in zip(ids, nodes)):
            skipped += 1
            continue
        names = [parser.nodes[node][1] if node else None for node in nodes[1:]]
        writer.add((position, time, event_type, *ids, *names, int(risky)))
    print(f"{skipped} events skipped, with entities that are not in the dataset")
    writers[PROCESS_DETAILS.name].add_rows(
        (index_ids[uuid], *pids) for uuid, pids in parser.processes.items() if uuid in index_ids
    )

    manifest_path = os.path.join(dataset_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    for spec in specs:
        num_rows = writers[spec.name].close()
        folder = os.path.join(dataset_dir, spec.name)
        shutil.rmtree(folder, ignore_errors=True)
        os.rename(staging[spec.name], folder)
        manifest["tables"][spec.name] = {
            "files": [file_name],
            "num_rows": num_rows,
            "columns": [list(column) for column in spec.columns],
        }
        print(f"{spec.name}: {num_rows} rows")
    with open(manifest_path + ".tmp", "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(manifest_path + ".tmp", manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", choices=sorted(PARSERS))
    parser.add_argument("--raw_dir", default="/data/", help="Folder of the JSON files")
    parser.add_argument(
        "--datasets_dir", default=os.environ.get("PIDSMAKER_DATASETS_DIR", DEFAULT_DATASETS_DIR)
    )
    args = parser.parse_args()
    database = DATASET_DEFAULT_CONFIG[args.dataset]["database"]
    add_details(args.dataset, args.raw_dir, os.path.join(args.datasets_dir, database))


if __name__ == "__main__":
    main()
