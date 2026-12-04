"""Copies of W&B runs logged offline without the paths and names of the machines that ran them,
for `pidsmaker benchmark wandb`: a run synced from such a copy shows placeholders instead of the
hostname, the user name and the folders of the machine, in its config, summary, metadata, console
logs and files. The placeholders are those of the bundles published on Hugging Face (see
upload.scrub_text), and `<host>` and `<user>`.

A run logged offline is a folder `offline-run-<time>-<id>/` with `run-<id>.wandb`, the log of its
records (protobuf messages, in the format of the LevelDB logs: 32 KB blocks of chunks, each with a
CRC32 of its type and data), and `files/`, the files uploaded with it. The copy has every string
field of the records and every text file cleaned; the other records and files are unchanged, but
the links to files of the artifacts of the run (e.g. scores, often pruned since) and the binary
files that contain the names of the machine (e.g. pickles with paths), which are left out.
"""

import getpass
import json
import os
import re
import shutil
import struct
import zlib

from pidsmaker.benchmark.upload import scrub_text

BLOCK = 32768
HEADER = 7  # checksum (4 bytes), length (2), type (1)
FULL, FIRST, MIDDLE, LAST = 1, 2, 3, 4
FILE_HEADER = struct.pack("<4sHB", b":W&B", 0xBEE1, 0)
TEXT_FILES = (".json", ".yaml", ".yml", ".txt", ".log", ".md", ".html", ".csv", ".svg")
USER_IN_PATH = re.compile(r"/(?:home|data\d*|scratch|mnt|Users)/([^/\s'\"<]+)/")


def _crc(kind, data):
    return zlib.crc32(data, zlib.crc32(bytes([kind]))) & 0xFFFFFFFF


def read_records(path):
    """The records (bytes) of a .wandb file. A record cut by the end of the file is left out."""
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != FILE_HEADER[:4]:
        raise ValueError(f"{path}: not the log of a W&B run")
    records, parts, pos = [], None, HEADER
    while pos + HEADER <= len(b):
        left = BLOCK - pos % BLOCK
        if left < HEADER:  # the end of a block is padded with zeros
            pos += left
            continue
        crc, length, kind = struct.unpack("<IHB", b[pos:pos + HEADER])
        if kind == 0 and length == 0:
            pos += left
            continue
        data = b[pos + HEADER:pos + HEADER + length]
        if len(data) < length:
            break
        if _crc(kind, data) != crc:
            raise ValueError(f"{path}: bad checksum at byte {pos}")
        pos += HEADER + length
        if kind == FULL:
            records.append(data)
        elif kind == FIRST:
            parts = [data]
        elif kind == MIDDLE and parts is not None:
            parts.append(data)
        elif kind == LAST and parts is not None:
            records.append(b"".join(parts + [data]))
            parts = None
    return records


def write_records(path, records):
    """Writes records (bytes) as a .wandb file, as W&B does."""
    out = bytearray(FILE_HEADER)
    for data in records:
        first = True
        while True:
            left = BLOCK - len(out) % BLOCK
            if left < HEADER:
                out += bytes(left)
                continue
            n = min(len(data), left - HEADER)
            chunk, data = data[:n], data[n:]
            kind = (FULL if not data else FIRST) if first else (LAST if not data else MIDDLE)
            out += struct.pack("<IHB", _crc(kind, chunk), n, kind) + chunk
            first = False
            if not data:
                break
    with open(path, "wb") as f:
        f.write(out)


def make_cleaner(hosts=(), users=()):
    """A function that replaces, in a string, the paths of the machines (upload.scrub_text), their
    names (with their domain) and the user names."""
    hosts = sorted({h for h in hosts if h and len(h) >= 4}, key=len, reverse=True)
    users = sorted({u for u in users if u and len(u) >= 3 and not u.startswith("<")}, key=len, reverse=True)
    host_re = re.compile(r"(?<![\w.-])(?:%s)(?:\.[\w-]+)*(?![\w-])" % "|".join(map(re.escape, hosts))) if hosts else None
    user_re = re.compile(r"(?<![\w-])(?:%s)(?![\w-])" % "|".join(map(re.escape, users))) if users else None

    def clean(s):
        if not s:
            return s
        s = scrub_text(s)
        if host_re:
            s = host_re.sub("<host>", s)
        if user_re:
            s = user_re.sub("<user>", s)
        return s

    return clean


def _is_repeated(field):
    return field.is_repeated if hasattr(field, "is_repeated") else field.label == field.LABEL_REPEATED


def clean_message(msg, clean):
    """Cleans every string field of a protobuf message, in place, recursively. Returns whether
    anything changed."""
    changed = False
    for field, value in msg.ListFields():
        if field.type == field.TYPE_STRING:
            if _is_repeated(field):
                new = [clean(v) for v in value]
                if new != list(value):
                    del value[:]
                    value.extend(new)
                    changed = True
            else:
                new = clean(value)
                if new != value:
                    setattr(msg, field.name, new)
                    changed = True
        elif field.type == field.TYPE_MESSAGE:
            if field.message_type.GetOptions().map_entry:
                val = field.message_type.fields_by_name["value"]
                items = dict(value)
                if val.type == val.TYPE_MESSAGE:
                    for v in items.values():
                        changed |= clean_message(v, clean)
                elif val.type == val.TYPE_STRING:
                    new = {k: clean(v) for k, v in items.items()}
                    if new != items:
                        value.clear()
                        value.update(new)
                        changed = True
            elif _is_repeated(field):
                for m in value:
                    changed |= clean_message(m, clean)
            else:
                changed |= clean_message(value, clean)
    return changed


def _machine_names(run_dir, records):
    """The hostnames and user names of the machine that logged a run."""
    from wandb.proto import wandb_internal_pb2 as pb

    hosts, users = set(), {getpass.getuser()}
    meta = os.path.join(run_dir, "files", "wandb-metadata.json")
    texts = []
    if os.path.isfile(meta):
        with open(meta) as f:
            m = json.load(f)
        hosts.add(m.get("host"))
        users.add(m.get("username"))
        texts += [str(m.get(k, "")) for k in ("executable", "root", "codePath", "program")]
    for data in records:
        rec = pb.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") == "run" and rec.run.host:
            hosts.add(rec.run.host)
    for t in texts:
        users.update(USER_IN_PATH.findall(t))
    return {h for h in hosts if h}, {u for u in users if u}


def clean_offline_run(run_dir, dest, hosts=(), users=()):
    """Writes into `dest` a copy of the offline run folder `run_dir` without the paths and names of
    its machine (and those of `hosts` and `users`), ready for `wandb sync`. Returns its path."""
    from wandb.proto import wandb_internal_pb2 as pb

    run_dir = run_dir.rstrip("/")
    logs = [f for f in os.listdir(run_dir) if f.endswith(".wandb")]
    if len(logs) != 1:
        raise ValueError(f"{run_dir}: expected one .wandb file, found {len(logs)}")
    records = read_records(os.path.join(run_dir, logs[0]))
    found_hosts, found_users = _machine_names(run_dir, records)
    clean = make_cleaner(found_hosts | set(hosts), found_users | set(users))
    machine_names = [n.encode() for n in (found_hosts | set(hosts) | found_users | set(users)) if n and len(n) >= 3]

    out = os.path.join(dest, os.path.basename(run_dir))
    os.makedirs(out, exist_ok=True)
    cleaned = []
    for data in records:
        rec = pb.Record()
        rec.ParseFromString(data)
        cleaned.append(rec.SerializeToString() if clean_message(rec, clean) else data)
    write_records(os.path.join(out, logs[0]), cleaned)

    src_files = os.path.join(run_dir, "files")
    if os.path.isdir(src_files):
        for root, _, names in os.walk(src_files):
            rel = os.path.relpath(root, run_dir)
            os.makedirs(os.path.join(out, rel), exist_ok=True)
            for name in names:
                src, dst = os.path.join(root, name), os.path.join(out, rel, name)
                if os.path.islink(src):  # a file of the artifacts (scores, ...), often pruned since
                    continue
                if name.endswith(TEXT_FILES):
                    try:
                        with open(src) as f:
                            text = f.read()
                    except UnicodeDecodeError:
                        shutil.copy2(src, dst)
                        continue
                    with open(dst, "w") as f:
                        f.write(clean(text))
                    continue
                with open(src, "rb") as f:
                    data = f.read()
                if any(n in data for n in machine_names):  # e.g. a pickle with paths: left out
                    continue
                shutil.copy2(src, dst)
    return out


def clean_summary(summary, run_dir=None):
    """A summary (dict) of a run without the paths and names of its machine."""
    hosts, users = _machine_names(run_dir, []) if run_dir else (set(), {getpass.getuser()})
    clean = make_cleaner(hosts, users)
    return json.loads(clean(json.dumps(summary)))
