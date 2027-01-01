"""Replay of an `EventStream`: propagation of the tags, alarms and gradients.

Tags are in [0, 1], where 0 is untrusted (integrity) or secret (confidentiality). Processes have
the integrity of their code, that of their environment, and the integrity and confidentiality of
their data. Objects only have the last two.

The rules are those of the original implementation (`policy/propTags.py`, `policy/alarms.py`),
including where it differs from the paper; such differences are marked by "Original:".

Training differentiates the integrity and confidentiality of the data of each node w.r.t. the
initial tags of the nodes and to the `lam` of the events that they come from. The original also
differentiates the other tags, but no loss depends on them.
"""

from .parameters import DEFAULT_THRESHOLDS, Gradients
from .stream import (
    CHMOD,
    CLONE,
    CREATE,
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
)

ALARMS = (
    "FileExec",
    "MkMemExecutable",
    "FileCorruption",
    "DataLeak",
    "RemoveIndicator",
    "MaliciousFileCreation",
    "PrivilegeEscalation",
    "MkFileExecutable",
)
(
    FILE_EXEC,
    MEMORY_EXEC,
    FILE_CORRUPTION,
    DATA_LEAK,
    REMOVE_INDICATOR,
    FILE_CREATION,
    PRIVILEGE_ESCALATION,
    FILE_EXECUTABLE,
) = range(8)
# Alarms whose object is a victim: only their process is reported
SUBJECT_ONLY_ALARMS = frozenset({FILE_CORRUPTION, REMOVE_INDICATOR})

# Positions of the thresholds
S_CODE, S_ENV, S_INTEGRITY, S_SECRECY, _, _, O_INTEGRITY, O_SECRECY = range(8)

# Tags recover with time towards these values, for benign and suspect processes
BENIGN_LEVEL, SUSPECT_LEVEL = 0.75, 0.45
DECAY_PERIOD = 4e9  # ns
MIN_GRADIENT = 1e-5


def replay(stream, parameters, attenuation, decay, train=False):
    """Replays the events from a fresh state.

    Args:
        attenuation: integrity that a file written by a benign process gains over its writer.
        decay: speed at which the tags of processes recover (0: never).
        train: raise all alarms and compute their gradients. Otherwise, an alarm is raised once
            per process, type of event and name of object.

    Returns:
        list of (event position, alarm, margin of the tag below its threshold), and the
        `Gradients` (None without `train`).
    """
    kinds, pids, ppids = stream.node_kind, stream.node_pid, stream.node_ppid
    num_nodes = len(kinds)
    code = [1.0] * num_nodes
    env = [1.0] * num_nodes
    integrity = [1.0] * num_nodes
    secrecy = [1.0] * num_nodes
    updated = [0] * num_nodes
    added = bytearray(num_nodes)
    live = {}  # {pid: [last node of the process, whether it is running]}
    created, raised = set(), set()
    alarms = []

    lams = [parameters.lam.get(key, 0.0) for key in stream.keys]
    taus = [parameters.tau.get(key, DEFAULT_THRESHOLDS) for key in stream.keys]
    keys = stream.keys

    benign_attenuation, suspect_attenuation = attenuation, attenuation / 2
    benign_rate, suspect_rate = 1.0 / pow(2, decay * 2), 1.0 / pow(2, decay)

    gradients = Gradients() if train else None
    if train:
        # For each node, the derivatives of its integrity w.r.t. the initial integrity of nodes
        # ({node: value}), and of its integrity and secrecy w.r.t. the lam of events
        # ({event key: value})
        d_init = [None] * num_nodes
        d_integrity = [None] * num_nodes
        d_secrecy = [None] * num_nodes

    def add_node(node, name):
        added[node] = 1
        if train:
            d_init[node], d_integrity[node], d_secrecy[node] = {node: 1.0}, {}, {}
        if kinds[node] != PROCESS:
            integrity[node], secrecy[node] = parameters.initial_tags(kinds[node], name)
            return
        pid = pids[node]
        process = live.get(pid)
        if process is not None and process[1]:
            origin = process[0]
            process[0] = node
        else:
            live[pid] = [node, True]
            # Original: a process with ppid == pid gets null tags. None does on the tested datasets
            parent = live.get(ppids[node]) if ppids[node] else None
            if parent is None or not parent[1]:
                return
            origin = parent[0]
        code[node], env[node] = code[origin], env[origin]
        integrity[node], secrecy[node] = integrity[origin], secrecy[origin]
        if train:  # Original: the gradients are shared with the origin, not copied
            d_init[node] = d_init[origin]
            d_integrity[node], d_secrecy[node] = d_integrity[origin], d_secrecy[origin]

    def lower_integrity(node, origin, value, key, lam):
        """The integrity of `node` drops towards `value`, that of `origin` (or a bit higher)."""
        old = integrity[node]
        if train:
            d_integrity[node] = _mix_lam(
                d_integrity[node], d_integrity[origin], key, lam, old - value
            )
            _mix_init(d_init[node], d_init[origin], lam)
        integrity[node] = (1 - lam) * value + lam * old

    def lower_secrecy(node, origin, value, key, lam):
        old = secrecy[node]
        if train:
            d_secrecy[node] = _mix_lam(d_secrecy[node], d_secrecy[origin], key, lam, old - value)
        secrecy[node] = (1 - lam) * value + lam * old

    def copy_tags(node, origin):
        integrity[node], secrecy[node] = integrity[origin], secrecy[origin]
        if train:
            d_init[node] = d_init[origin].copy()
            d_integrity[node] = d_integrity[origin].copy()
            d_secrecy[node] = d_secrecy[origin].copy()

    columns = (
        stream.time,
        stream.type,
        stream.src,
        stream.dst,
        stream.dst2,
        stream.flag,
        stream.key,
    )
    for position, (time, kind, s, o, o2, flag, key) in enumerate(
        zip(*(column.tolist() for column in columns))
    ):
        if not added[s]:
            add_node(s, keys[key][0])
        if o != NO_NODE:
            if not added[o]:
                add_node(o, keys[key][2])
            if o2 != NO_NODE and not added[o2]:
                add_node(o2, keys[key][3])
            o_kind = kinds[o]

        if kind == EXIT:
            live[pids[s]][1] = False
            continue

        tau, lam = taus[key], lams[key]

        # 1. Alarms, on the tags before the event. `target`: the (threshold, node) that the loss
        # of an alarm is computed on.
        alarm = None
        if kind == WRITE:
            if integrity[s] < tau[S_INTEGRITY]:
                if o_kind == NETFLOW:
                    if secrecy[s] < tau[S_SECRECY] and secrecy[o] >= tau[O_SECRECY]:
                        alarm = DATA_LEAK
                        margin = min(tau[S_INTEGRITY] - integrity[s], tau[S_SECRECY] - secrecy[s])
                elif integrity[o] >= tau[O_INTEGRITY] and (pids[s], keys[key][2]) not in created:
                    alarm, margin = FILE_CORRUPTION, tau[S_INTEGRITY] - integrity[s]
        elif kind == EXECVE or kind == LOAD:
            if o_kind == FILE and code[s] > tau[S_CODE] and integrity[o] < tau[O_INTEGRITY]:
                alarm, margin = FILE_EXEC, tau[O_INTEGRITY] - integrity[o]
        elif kind == CREATE:
            created.add((pids[s], keys[key][2]))
            if o_kind == FILE and integrity[s] < tau[S_INTEGRITY]:
                alarm, margin = FILE_CREATION, tau[S_INTEGRITY] - integrity[s]
        elif kind == REMOVE or kind == RENAME:
            if o_kind != NETFLOW and integrity[o] >= tau[O_INTEGRITY]:
                if integrity[s] < tau[S_INTEGRITY] and (pids[s], keys[key][2]) not in created:
                    alarm, margin = FILE_CORRUPTION, tau[S_INTEGRITY] - integrity[s]
            elif kind == REMOVE and o_kind == FILE and integrity[o] < tau[O_INTEGRITY]:
                alarm, margin = REMOVE_INDICATOR, tau[O_INTEGRITY] - integrity[o]
        elif flag:
            if kind == CHMOD:
                if integrity[o] < tau[O_INTEGRITY]:
                    alarm, margin = FILE_EXECUTABLE, tau[O_INTEGRITY] - integrity[o]
            elif integrity[s] < tau[S_INTEGRITY]:
                if kind == MPROTECT or kind == MMAP:
                    alarm, margin = MEMORY_EXEC, tau[S_INTEGRITY] - integrity[s]
                elif kind == SET_UID:
                    alarm, margin = PRIVILEGE_ESCALATION, tau[S_INTEGRITY] - integrity[s]

        if alarm is not None:
            if train:
                alarms.append((position, alarm, margin))
                thresholds = gradients.tau.get(key)
                if thresholds is None:
                    thresholds = gradients.tau[key] = [0] * len(tau)
                if kind == EXECVE or kind == LOAD or kind == CHMOD:
                    _add_loss(
                        gradients,
                        thresholds,
                        O_INTEGRITY,
                        integrity[o] - tau[O_INTEGRITY],
                        d_integrity[o],
                        d_init[o],
                    )
                else:  # Original: also when the alarm is on the object (RemoveIndicator)
                    _add_loss(
                        gradients,
                        thresholds,
                        S_INTEGRITY,
                        integrity[s] - tau[S_INTEGRITY],
                        d_integrity[s],
                        d_init[s],
                    )
                    if alarm == DATA_LEAK:
                        _add_loss(
                            gradients,
                            thresholds,
                            S_SECRECY,
                            secrecy[s] - tau[S_SECRECY],
                            d_secrecy[s],
                        )
            elif o == NO_NODE:
                alarms.append((position, alarm, margin))
            else:
                alert = (pids[s], kind, keys[key][2])
                if alert not in raised:
                    raised.add(alert)
                    alarms.append((position, alarm, margin))

        # 2. Propagation of the tags
        if o == NO_NODE:
            continue
        if kind == READ:
            changed = False
            if integrity[s] > integrity[o]:
                lower_integrity(s, o, integrity[o], key, lam)
                changed = True
            if secrecy[s] > secrecy[o]:
                lower_secrecy(s, o, secrecy[o], key, lam)
                changed = True
            updated[s] = time
            if train and changed:
                _prune(d_init[s], d_integrity[s], d_secrecy[s])
            continue  # the tags of `s` are up to date: nothing to recover

        if kind == WRITE:
            if o_kind == NETFLOW or o_kind == PROCESS:
                gain = None
            elif code[s] > tau[S_CODE]:
                gain = benign_attenuation if env[s] > tau[S_ENV] else suspect_attenuation
            else:
                gain = 0
            if gain is not None:
                value = min(1, integrity[s] + gain) if gain else integrity[s]
                if integrity[o] > value:
                    lower_integrity(o, s, value, key, lam)
                value = min(1, secrecy[s] + gain) if gain else secrecy[s]
                if secrecy[o] > value:
                    lower_secrecy(o, s, value, key, lam)
                updated[o] = time
        elif kind == CREATE:
            copy_tags(o, s)
            updated[o] = time
        elif kind == CLONE:
            if o_kind != PROCESS:
                continue
            code[o], env[o] = code[s], env[s]
            copy_tags(o, s)
            updated[o] = time
        elif kind == LOAD:
            if integrity[o] < code[s]:
                code[s] = (1 - lam) * integrity[o] + lam * code[s]
            if integrity[s] > integrity[o]:
                lower_integrity(s, o, integrity[o], key, lam)
            if secrecy[s] > secrecy[o]:
                lower_secrecy(s, o, secrecy[o], key, lam)
            updated[s] = time
        elif kind == EXECVE:
            if code[s] > tau[S_CODE] and env[s] > tau[S_ENV]:
                code[s] = integrity[o]
                integrity[s] = secrecy[s] = 1.0
                if train:
                    d_init[s], d_integrity[s], d_secrecy[s] = {s: 1.0}, {}, {}
            else:
                if code[s] <= tau[S_CODE]:
                    env[s] = code[s]
                code[s] = integrity[o]
                if integrity[s] > integrity[o]:
                    lower_integrity(s, o, integrity[o], key, lam)
                if secrecy[s] > secrecy[o]:
                    lower_secrecy(s, o, secrecy[o], key, lam)
            updated[s] = time
        elif kind == RENAME:
            if o2 != NO_NODE:
                copy_tags(o2, o)
                updated[o2] = time

        # 3. The tags of benign and suspect processes recover with time
        if kind != RENAME:
            if updated[s] == 0:
                updated[s] = time
            elif code[s] > tau[S_CODE] and env[s] != tau[S_ENV]:
                benign = env[s] > tau[S_ENV]
                level = BENIGN_LEVEL if benign else SUSPECT_LEVEL
                # In the order of the logs, time can go backwards. The original then gets tags
                # above 1, without effect on its alarms on THEIA_E3
                elapsed = max(time - updated[s], 0)
                keep = pow(benign_rate if benign else suspect_rate, elapsed / DECAY_PERIOD)
                value = keep * integrity[s] + (1 - keep) * level
                if integrity[s] < value:
                    integrity[s] = value
                    if train:
                        _scale(d_init[s], keep)
                        _scale(d_integrity[s], keep)
                if not benign:  # Original: the confidentiality of benign processes never recovers
                    value = keep * secrecy[s] + (1 - keep) * level
                    if secrecy[s] < value:
                        secrecy[s] = value
                        if train:
                            _scale(d_secrecy[s], keep)
                updated[s] = time

        if train:
            _prune(d_init[s], d_integrity[s], d_secrecy[s])
            _prune(d_init[o], d_integrity[o], d_secrecy[o])
            if o2 != NO_NODE:
                _prune(d_init[o2], d_integrity[o2], d_secrecy[o2])

    if train:
        gradients.num_alarms = len(alarms)
    return alarms, gradients


def _add_loss(gradients, thresholds, i, distance, d_lam, d_init=None):
    """Adds the loss (1 - distance)^2 of an alarm, on the threshold `i` of its event."""
    gradients.loss += (1 - distance) * (1 - distance)
    slope = 2 * distance - 2
    thresholds[i] += -slope
    for key, value in d_lam.items():
        gradients.lam[key] = gradients.lam.get(key, 0) + slope * value
    if d_init is not None:
        for node, value in d_init.items():
            gradients.nodes.setdefault(node, []).append(slope * value)


def _mix_lam(d_old, d_new, key, lam, drop):
    """Derivatives w.r.t. the lam of the events of lam * old + (1 - lam) * new."""
    mixed = {k: lam * v for k, v in d_old.items() if k != key}
    for k, v in d_new.items():
        if k != key:
            mixed[k] = mixed[k] + (1 - lam) * v if k in mixed else (1 - lam) * v
    mixed[key] = lam * d_old.get(key, 0) + (1 - lam) * d_new.get(key, 0) + drop
    return mixed


def _mix_init(d_old, d_new, lam):
    """Same as `_mix_lam` w.r.t. the initial tags, in place."""
    for k in d_old:
        d_old[k] *= lam
    for k, v in d_new.items():
        d_old[k] = d_old[k] + (1 - lam) * v if k in d_old else (1 - lam) * v


def _scale(derivatives, factor):
    for k in derivatives:
        derivatives[k] *= factor


def _prune(*all_derivatives):
    for derivatives in all_derivatives:
        small = [k for k, v in derivatives.items() if -MIN_GRADIENT < v < MIN_GRADIENT]
        for k in small:
            del derivatives[k]
