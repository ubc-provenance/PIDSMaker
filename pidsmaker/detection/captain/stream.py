"""The events replayed by CAPTAIN, as arrays."""

from dataclasses import dataclass

import numpy as np

EVENT_TYPES = (
    "read",
    "write",
    "load",
    "execve",
    "create",
    "clone",
    "remove",
    "rename",
    "chmod",
    "set_uid",
    "mprotect",
    "mmap",
    "exit",
)
READ, WRITE, LOAD, EXECVE, CREATE, CLONE, REMOVE, RENAME = range(8)
CHMOD, SET_UID, MPROTECT, MMAP, EXIT = range(8, 13)

# Kinds of nodes
PROCESS, FILE, NETFLOW = range(3)

NO_NODE = -1


@dataclass
class EventStream:
    """Events in replay order, and the nodes they refer to by position.

    Files can be renamed over time, so names are given per event.
    `key` identifies the (subject name, type, object name[, second object name]) of an event,
    listed in `keys`.
    """

    time: np.ndarray
    type: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    dst2: np.ndarray
    # Whether the arguments of the system call are dangerous: executable memory (mmap, mprotect),
    # an execute permission (chmod) or the root user (set_uid)
    flag: np.ndarray
    key: np.ndarray
    keys: list  # [(subject name, event type, object name[, second object name])]
    row: np.ndarray  # position of the event before the repeated ones were skipped
    node_ids: list
    node_kind: list
    node_pid: list  # process identifiers: a process inherits the tags of a live one with its pid
    node_ppid: list
    node_name: list  # last name of each node

    def __len__(self):
        return len(self.time)


def build_stream(
    time, event_type, nodes, names, flag, name_values, node_info, row=None, skip_repeated=True
):
    """`EventStream` of events given in replay order.

    Args:
        time, event_type, flag: arrays with one value per event.
        nodes: (subject, object, second object) IDs of each event, `NO_NODE` if there is none.
        names: their (subject, object, second object) names, as positions in `name_values`.
        name_values: list of names.
        node_info: function that returns the kinds, pids and ppids of an array of node IDs.
        skip_repeated: skip the events with the same type, subject and object as the previous one.
    """
    subject, obj, obj2 = nodes
    row = np.arange(len(time)) if row is None else row
    if skip_repeated and len(time):
        new = np.ones(len(time), dtype=bool)
        new[1:] = (
            (subject[1:] != subject[:-1])
            | (obj[1:] != obj[:-1])
            | (event_type[1:] != event_type[:-1])
        )
        time, event_type, flag, row = time[new], event_type[new], flag[new], row[new]
        subject, obj, obj2 = subject[new], obj[new], obj2[new]
        names = [name[new] for name in names]

    node_ids, positions = np.unique(np.concatenate([subject, obj, obj2]), return_inverse=True)
    if len(node_ids) and node_ids[0] == NO_NODE:
        node_ids, positions = node_ids[1:], positions - 1  # so that NO_NODE keeps its value
    all_names = np.concatenate(names)
    last_name = np.zeros(len(node_ids), dtype=np.int64)
    n = len(time)
    occurrences = np.arange(len(positions)) % max(n, 1)  # index of the event of each position
    order = np.argsort(occurrences, kind="stable")
    order = order[positions[order] >= 0]
    last_name[positions[order]] = all_names[order]  # the last assignment is kept
    kinds, pids, ppids = node_info(node_ids)

    subject, obj, obj2 = positions[:n], positions[n : 2 * n], positions[2 * n :]
    s_name, o_name, o2_name = names
    # Unique (subject name, type, object name, second object name)
    parts = [s_name, event_type, np.where(obj < 0, -1, o_name), np.where(obj2 < 0, -1, o2_name)]
    key = np.zeros(n, dtype=np.int64)
    for part in parts:
        values, codes = np.unique(part, return_inverse=True)
        _, key = np.unique(key * len(values) + codes, return_inverse=True)
    first = np.unique(key, return_index=True)[1]
    keys = []
    for i in first.tolist():
        names_of_key = [name_values[s_name[i]], EVENT_TYPES[event_type[i]]]
        names_of_key += [name_values[p[i]] for p in parts[2:] if p[i] >= 0]
        keys.append(tuple(names_of_key))

    return EventStream(
        time=np.asarray(time, dtype=np.int64),
        type=np.asarray(event_type, dtype=np.int8),
        src=subject.astype(np.int32),
        dst=obj.astype(np.int32),
        dst2=obj2.astype(np.int32),
        flag=np.asarray(flag, dtype=bool),
        key=key.astype(np.int32),
        keys=keys,
        row=np.asarray(row, dtype=np.int64),
        node_ids=node_ids.tolist(),
        node_kind=list(kinds),
        node_pid=list(pids),
        node_ppid=list(ppids),
        node_name=[name_values[i] for i in last_name],
    )
