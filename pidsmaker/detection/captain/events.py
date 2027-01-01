"""Reads the events of DARPA TC datasets as an `EventStream`.

Events are read from the event table rather than from the graphs, whose vocabulary of edge types
does not have the executions of libraries, deletions, renamings, permissions, etc.

CAPTAIN depends on the order of events, and many have the same timestamp. Those of the event table
are sorted by time, then by their order in the logs (`_id`): they are stored by `event_uuid`.

The event table misses the names of objects at the time of events, the arguments of system calls
and the second file of renamings. Datasets can have them in `EVENT_DETAILS_TABLE`, one row per event
replayed by CAPTAIN, read in the order of the logs like the original implementation. The identifiers
of processes, in `PROCESS_DETAILS_TABLE`, are a separate option.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from pidsmaker.config.schemas import edge_reversed
from pidsmaker.utils.utils import datetime_to_ns_time_US

from .stream import (
    CHMOD,
    CLONE,
    CREATE,
    EVENT_TYPES,
    EXECVE,
    EXIT,
    FILE,
    LOAD,
    MMAP,
    MPROTECT,
    NETFLOW,
    NO_NODE,
    PROCESS,
    READ,
    REMOVE,
    RENAME,
    SET_UID,
    WRITE,
    build_stream,
)

EVENT_DETAILS_TABLE = "event_details_table"
PROCESS_DETAILS_TABLE = "process_details_table"

OPERATIONS = {
    "EVENT_READ": READ,
    "EVENT_RECVFROM": READ,
    "EVENT_RECVMSG": READ,
    "EVENT_READ_SOCKET_PARAMS": READ,
    "EVENT_WRITE": WRITE,
    "EVENT_SENDTO": WRITE,
    "EVENT_SENDMSG": WRITE,
    "EVENT_WRITE_SOCKET_PARAMS": WRITE,
    "EVENT_MMAP": LOAD,  # of a file, the only ones of the event table
    "EVENT_LOADLIBRARY": LOAD,
    "EVENT_EXECUTE": EXECVE,
    "EVENT_CREATE_OBJECT": CREATE,
    "EVENT_CLONE": CLONE,
    "EVENT_FORK": CLONE,
    "EVENT_UNLINK": REMOVE,
    "EVENT_RENAME": RENAME,
    "EVENT_MODIFY_FILE_ATTRIBUTES": CHMOD,
    "EVENT_CHANGE_PRINCIPAL": SET_UID,
    "EVENT_MPROTECT": MPROTECT,
    "EVENT_EXIT": EXIT,
}
NO_OBJECT = (SET_UID, MPROTECT, MMAP, EXIT)  # they only concern the subject


class EventReader:
    """Reads streams of events. The nodes of the dataset are only read once."""

    def __init__(self, cfg, connect):
        self.cfg = cfg
        self.connect = connect
        self.details = cfg.training.captain.event_details
        self.process_ids = cfg.training.captain.process_ids
        for option, table in (
            ("event_details", EVENT_DETAILS_TABLE),
            ("process_ids", PROCESS_DETAILS_TABLE),
        ):
            if cfg.training.captain[option] and table not in connect.manifest["tables"]:
                raise ValueError(
                    f"{cfg.dataset.name} has no `{table}`, required by "
                    f"`training.captain.{option}=True`. Build it from the logs with "
                    "`dataset_preprocessing/darpa_tc/add_event_details.py` (CADETS_E3 and THEIA_E3)."
                )
        self._read_nodes()

    def _query(self, sql):
        with self.connect.cursor() as cur:
            cur.execute(sql)
            columns = cur.fetchnumpy()
        return [
            np.ma.filled(column, NO_NODE) if column.dtype != object else column
            for column in columns.values()
        ]

    def _read_nodes(self):
        """Kind and name of each node, by `index_id`."""
        ids, kinds, names = [], [], []
        for kind, table, name in (
            (PROCESS, "subject_node_table", f"coalesce({_known('path')}, {_known('cmd')})"),
            (FILE, "file_node_table", _known("path")),
            (NETFLOW, "netflow_node_table", _known("dst_addr")),
        ):
            index_ids, values = self._query(
                f"SELECT index_id::BIGINT AS id, coalesce({name}, '') AS name FROM {table}"
            )
            ids.append(index_ids)
            kinds.append(np.full(len(index_ids), kind))
            names.append(np.asarray(values, dtype=object))
        ids = np.concatenate(ids)
        codes, values = pd.factorize(np.concatenate(names))
        self.names = [name or None for name in values]
        size = int(ids.max(initial=0)) + 1
        self.kind_of = np.zeros(size, dtype=np.int8)
        self.name_of = np.zeros(size, dtype=np.int64)
        self.kind_of[ids] = np.concatenate(kinds)
        self.name_of[ids] = codes

        self.pid_of = {}
        if self.process_ids:
            rows = self._query(
                f"SELECT index_id AS id, pid, coalesce(ppid, {NO_NODE}) AS ppid FROM {PROCESS_DETAILS_TABLE}"
            )
            for node, pid, ppid in zip(*(column.tolist() for column in rows)):
                self.pid_of[node] = (pid, None if ppid == NO_NODE else ppid)

    def _node_info(self, node_ids):
        # Without identifiers, processes only inherit the tags of their parent by clone events
        pids = [self.pid_of.get(node, (("node", node), None)) for node in node_ids.tolist()]
        return self.kind_of[node_ids].tolist(), [p[0] for p in pids], [p[1] for p in pids]

    def _during(self, dates):
        """SQL condition of the events of these days."""
        timezone = self.cfg.dataset.timezone
        conditions = []
        for day in dates:
            next_day = date.fromisoformat(day) + timedelta(days=1)
            start, end = (
                datetime_to_ns_time_US(f"{d} 00:00:00", timezone) for d in (day, next_day)
            )
            conditions.append(f"(timestamp_rec >= {start} AND timestamp_rec < {end})")
        return " OR ".join(conditions) or "FALSE"

    def read(self, dates):
        """`EventStream` of these days."""
        return self._read_details(dates) if self.details else self._read_events(dates)

    def _read_events(self, dates):
        cases = " ".join(f"WHEN '{op}' THEN {i}" for op, i in OPERATIONS.items())
        reversed_operations = ", ".join(f"'{op}'" for op in OPERATIONS if op in edge_reversed)
        time, event_type, src, dst, is_reversed = self._query(
            f"""SELECT timestamp_rec, CASE operation {cases} END::TINYINT AS type,
                src_index_id::BIGINT AS src, dst_index_id::BIGINT AS dst,
                operation IN ({reversed_operations}) AS reversed
            FROM event_table
            WHERE ({self._during(dates)}) AND type IS NOT NULL
            ORDER BY timestamp_rec, _id"""
        )
        is_reversed = is_reversed.astype(bool)
        subject, obj = np.where(is_reversed, dst, src), np.where(is_reversed, src, dst)
        obj[np.isin(event_type, NO_OBJECT)] = NO_NODE
        no_node = np.full(len(time), NO_NODE)
        return build_stream(
            time,
            event_type,
            (subject, obj, no_node),
            (self.name_of[subject], self.name_of[obj], no_node),
            # The arguments of system calls are unknown: no alarm is raised on them
            flag=np.zeros(len(time), dtype=bool),
            name_values=self.names,
            node_info=self._node_info,
        )

    def _read_details(self, dates):
        columns = ("object_name", "object2_name")
        during = self._during(dates)
        cases = " ".join(f"WHEN '{name}' THEN {i}" for i, name in enumerate(EVENT_TYPES))
        # Names are replaced by their positions in the sorted list of names, to save memory
        names = f"""(SELECT name, row_number() OVER (ORDER BY name) - 1 AS id FROM (
            SELECT DISTINCT unnest([{", ".join(f"coalesce({c}, '')" for c in columns)}]) AS name
            FROM {EVENT_DETAILS_TABLE} WHERE {during}))"""
        joins = " ".join(
            f"JOIN {names} AS n{i} ON n{i}.name = coalesce({c}, '')" for i, c in enumerate(columns)
        )
        time, event_type, subject, obj, obj2, flag, *codes = self._query(
            f"""SELECT timestamp_rec, CASE type {cases} END::TINYINT AS event_type, subject_id AS s,
                coalesce(object_id, {NO_NODE}) AS o, coalesce(object2_id, {NO_NODE}) AS o2,
                risky::BOOLEAN AS risky, n0.id AS n0, n1.id AS n1
            FROM {EVENT_DETAILS_TABLE} {joins} WHERE {during} ORDER BY position"""
        )
        values = self._query(f"SELECT name FROM {names} ORDER BY id")[0]
        # Processes have the name of their node, placed after those of the objects
        subject_names = self.name_of[subject] + len(values)
        return build_stream(
            time,
            event_type,
            (subject, obj, obj2),
            (subject_names, *codes),
            flag=flag,
            name_values=[name or None for name in values.tolist()] + self.names,
            node_info=self._node_info,
            skip_repeated=False,  # already done
        )


def _known(column):
    return f"CASE WHEN {column} IN ('null', 'None', '') THEN NULL ELSE {column} END"
