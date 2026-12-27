"""General utility functions for PIDSMaker.

Provides commonly used utilities including:
- Timestamp conversion (nanoseconds ↔ datetime)
- Hashing and string manipulation
- Database connection handling
- File I/O and path management
- Logging and progress tracking (log, log_tqdm)
- Statistical functions (mean, std, percentile)
- Random seed setting for reproducibility
"""

import csv
import hashlib
import os
import random
import shutil
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime
from time import mktime

import networkx as nx
import nltk
import numpy as np
import pytz
import torch

# The tokenizer data of `word_tokenize` (punkt_tab, since nltk 3.8.2). NLTK >= 3.10 neither reads
# nor installs data in a folder that other accounts can write to, e.g. a ~/nltk_data created with
# a umask of 002 (the default on Ubuntu), so missing data goes into a private folder of PIDSMaker.
NLTK_DIR = os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "pidsmaker", "nltk_data"
)


def _ensure_punkt_tab():
    if os.path.isdir(NLTK_DIR) and NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DIR)
    try:  # Only hit the network when the tokenizer data is actually missing
        with warnings.catch_warnings():  # the folders NLTK refuses: handled below
            warnings.simplefilter("ignore", RuntimeWarning)
            nltk.data.find("tokenizers/punkt_tab")
        return
    except LookupError:
        pass
    try:
        os.makedirs(NLTK_DIR, mode=0o755, exist_ok=True)
        os.chmod(NLTK_DIR, 0o755)  # not writable by the group, whatever the umask
    except OSError:  # e.g. a read-only home: `word_tokenize` raises the error of NLTK
        return
    if NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DIR)
    nltk.download("punkt_tab", download_dir=NLTK_DIR, quiet=True)


_ensure_punkt_tab()

from pidsmaker.config import update_cfg_for_multi_dataset
from pidsmaker.utils import console


def stringtomd5(originstr):
    """Convert string to MD5 hash (using SHA256).

    Args:
        originstr: String to hash

    Returns:
        str: Hexadecimal hash digest
    """
    originstr = originstr.encode("utf-8")
    signaturemd5 = hashlib.sha256()
    signaturemd5.update(originstr)
    return signaturemd5.hexdigest()


def ns_time_to_datetime(ns):
    """
    :param ns: int nano timestamp
    :return: datetime   format: 2013-10-10 23:40:00.000000000
    """
    dt = datetime.fromtimestamp(int(ns) // 1000000000)
    s = dt.strftime("%Y-%m-%d %H:%M:%S")
    s += "." + str(int(int(ns) % 1000000000)).zfill(9)
    return s


def ns_time_to_datetime_US(ns, timezone="US/Eastern"):
    """
    :param ns: int nano timestamp
    :return: datetime   format: 2013-10-10 23:40:00.000000000
    """
    tz = pytz.timezone(timezone)
    dt = pytz.datetime.datetime.fromtimestamp(int(ns) // 1000000000, tz)
    s = dt.strftime("%Y-%m-%d %H:%M:%S")
    s += "." + str(int(int(ns) % 1000000000)).zfill(9)
    return s


def time_to_datetime_US(s, timezone="US/Eastern"):
    """
    :param ns: int nano timestamp
    :return: datetime   format: 2013-10-10 23:40:00
    """
    tz = pytz.timezone(timezone)
    dt = pytz.datetime.datetime.fromtimestamp(int(s), tz)
    s = dt.strftime("%Y-%m-%d %H:%M:%S")

    return s


def datetime_to_ns_time(date):
    """
    :param date: str   format: %Y-%m-%d %H:%M:%S   e.g. 2013-10-10 23:40:00
    :return: nano timestamp
    """
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    timeStamp = int(time.mktime(timeArray))
    timeStamp = timeStamp * 1000000000
    return timeStamp


def datetime_to_ns_time_US(date, timezone="US/Eastern"):
    """
    :param date: str   format: %Y-%m-%d %H:%M:%S   e.g. 2013-10-10 23:40:00
    :return: nano timestamp
    """
    tz = pytz.timezone(timezone)
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = timestamp * 1000000000
    return int(timeStamp)


def datetime_to_timestamp_US(date, timezone="US/Eastern"):
    """
    :param date: str   format: %Y-%m-%d %H:%M:%S   e.g. 2013-10-10 23:40:00
    :return: nano timestamp
    """
    tz = pytz.timezone(timezone)
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = timestamp
    return int(timeStamp)


def OPTC_datetime_to_timestamp_US(date, timezone="Etc/GMT+4"):
    """convert OPTC datetime string to timestamp in nanoseconds"""
    date = date.replace("-04:00", "")
    if "." in date:
        date, ms = date.split(".")
    else:
        ms = "0"
    tz = pytz.timezone("Etc/GMT+4")
    timeArray = time.strptime(date, "%Y-%m-%dT%H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = timestamp * 1000 + int(ms.ljust(3, "0")[:3])
    return int(timeStamp) * 1000000


def init_database_connection(cfg):
    """(cursor, connection) of the database of the dataset (see `pidsmaker/utils/database.py`)."""
    from pidsmaker.utils.database import init_database_connection as _init

    return _init(cfg)


def std(t):
    t = np.array(t)
    return np.std(t)


def var(t):
    t = np.array(t)
    return np.var(t)


def mean(t):
    t = np.array(t)
    return np.mean(t)


def percentile_90(t):
    sorted_data = np.sort(t)
    Q = np.percentile(sorted_data, 90)
    return Q


def gen_darpa_rw_file(walk_len, corpus_fd, adjfilename, overall_fd, num_walks=10):
    adj_list = {}
    back_adj_list = {}
    with open(adjfilename, "r") as adj_file:
        for line in log_tqdm(adj_file, desc="Creating adj list"):
            line = line.strip().split(",")
            srcID = line[0]
            dstID = line[1]
            edgeLabel = line[4]

            if srcID not in adj_list:
                adj_list[srcID] = {}

            if dstID not in adj_list[srcID]:
                adj_list[srcID][dstID] = set()

            if dstID not in back_adj_list:
                back_adj_list[dstID] = {}

            if srcID not in back_adj_list[dstID]:
                back_adj_list[dstID][srcID] = set()

            adj_list[srcID][dstID].add(edgeLabel)
            back_adj_list[dstID][srcID].add(edgeLabel)

    if True:
        lines_buffer = []

        # Computing random neighbors for each iteration is extremely slow.
        # We thus pre-compute a list of random indices for all unique numbers of neighbors.
        # These indices can then be accessed given the length of the neighbors.
        unique_neighbors_count = set(len(v) for v in adj_list.values()) | set(
            len(v) for v in back_adj_list.values()
        )
        cache_size = 10 * len(adj_list) * num_walks * walk_len
        random_cache = {
            count: np.random.randint(0, count, size=cache_size) for count in unique_neighbors_count
        }
        random_idx = {count: 0 for count in unique_neighbors_count}

        def get_rand(count):
            if count not in random_cache:
                return np.random.randint(0, count)
            idx = random_idx[count]
            val = random_cache[count][idx]
            random_idx[count] = (idx + 1) % cache_size  # Wrap-around cache
            return val

        for src in log_tqdm(adj_list, desc="Forward random walking"):
            walk_num = len(adj_list[src]) * num_walks
            for i in range(walk_num):
                start = src
                path_sentence = []
                for j in range(walk_len):
                    start_keys = list(adj_list[start].keys())
                    dst = start_keys[get_rand(len(start_keys))]

                    start_dst = list(adj_list[start][dst])
                    edge_type = start_dst[get_rand(len(start_dst))]

                    if len(path_sentence) == 0:
                        # path_sentence.append(f"{graph.nodes[start]['label']},{edge_type},{graph.nodes[dst]['label']}")
                        path_sentence.append(f"{start},{edge_type},{dst}")
                    else:
                        # path_sentence.append(f"{edge_type},{graph.nodes[dst]['label']}")
                        path_sentence.append(f"{edge_type},{dst}")

                    if dst not in adj_list:
                        break
                    else:
                        start = dst

                # We do not consider the nodes without any outgoing edges.
                # We only record the paths.
                if len(path_sentence) != 0:
                    path_str = ",".join(path_sentence)
                    lines_buffer.append(path_str)

        # Run bidirectional random walking to ensure that every node appears in the corpus
        # Missing sink nodes leads to issues when training A La Carte Matrix
        for dst in log_tqdm(back_adj_list, desc="Backward random walking"):
            walk_num = len(back_adj_list[dst]) * num_walks  # NOTE: it seems a lot
            for i in range(walk_num):
                start = dst
                path_sentence = []
                for j in range(walk_len):
                    start_keys = list(back_adj_list[start].keys())
                    src = start_keys[get_rand(len(start_keys))]

                    start_src = list(back_adj_list[start][src])
                    edge_type = start_src[get_rand(len(start_src))]

                    if len(path_sentence) == 0:
                        # path_sentence.append(f"{graph.nodes[start]['label']},{edge_type},{graph.nodes[dst]['label']}")
                        path_sentence.append(f"{start},{edge_type},{src}")
                    else:
                        # path_sentence.append(f"{edge_type},{graph.nodes[dst]['label']}")
                        path_sentence.append(f"{edge_type},{src}")

                    if src not in back_adj_list:
                        break
                    else:
                        start = src

                # We do not consider the nodes without any outgoing edges.
                # We only record the paths.
                if len(path_sentence) != 0:
                    path_str = ",".join(path_sentence)
                    lines_buffer.append(path_str)

        lines = "\n".join(lines_buffer)
        corpus_fd.write(lines)
        overall_fd.write(lines)


def gen_darpa_adj_files(graph, filename):
    with open(filename, "w") as f:
        writer = csv.writer(f)
        for u, v, k in graph.edges:
            # srcID, dstID, srcLabel, dstLabel, edgeLabel
            data = [
                u,
                v,
                graph.nodes[u]["label"],
                graph.nodes[v]["label"],
                graph.edges[u, v, k]["label"] if "label" in graph.edges[u, v, k] else "",
                graph.nodes[u]["node_type"],
                graph.nodes[v]["node_type"],
            ]
            writer.writerow(data)
        f.close()


def get_all_files_from_folders(base_dir: str, folders: list[str]):
    paths = [
        os.path.abspath(os.path.join(base_dir, sub, f))
        for sub in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, sub)) and sub in folders
        for f in os.listdir(os.path.join(base_dir, sub))
    ]
    paths.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return paths


def get_all_graphs_for_dates(base_dir: str, dates: list[str]):
    return get_all_files_from_folders(base_dir, [f"graph_{date}" for date in dates])


def load_graphs_for_dates(base_dir: str, dates: list[str]):
    """Loads all graph snapshots for a given list of dates."""
    return [
        torch.load(path, weights_only=False)
        for date in dates
        for path in get_all_graphs_for_dates(base_dir, [date])
    ]


def get_all_filelist(filepath):
    """get all file paths under the given filepath recursively"""
    file_paths = []
    for root, dirs, files in os.walk(filepath):
        for file in files:
            full_path = os.path.join(root, file)
            abs_path = os.path.abspath(full_path)
            file_paths.append(abs_path)
    return file_paths


def listdir_sorted(path: str):
    files = os.listdir(path)
    files.sort(key=lambda f: int("".join(filter(str.isdigit, f))))  # sorted by ascending number
    return files


def remove_underscore_keys(data, keys_to_keep=[], keys_to_rm=[]):
    for key in list(data.keys()):
        if (key in keys_to_rm) or (key.startswith("_") and key not in keys_to_keep):
            del data[key]
        elif isinstance(data[key], dict):
            data[key] = dict(data[key])
            remove_underscore_keys(data[key], keys_to_keep, keys_to_rm)
    return data


def log(msg: str = "", return_line=False, pre_return_line=False, *args, **kwargs):
    """Prints `msg` after the time of day (see `pidsmaker.utils.console`)."""
    if pre_return_line:
        print(flush=True)
    console.log(msg, *args, **kwargs)
    if return_line:
        print(flush=True)


def log_tqdm(iterator, desc="", logging=True, **kwargs):
    """Progress bar of a loop in a terminal; in log files, `desc` is logged once per task
    (unless not `logging`)."""
    if not console.INTERACTIVE and not logging:
        return iterator
    return console.progress(iterator, desc=desc, **kwargs)


LOW_MEMORY_GB = 16


def available_memory_gb():
    """RAM usable by this process, in GB: the RAM of the machine, or the memory limit of its
    cgroup (e.g. of a container or of an HPC job) if it is lower. None if it cannot be read."""
    try:
        import psutil

        total = psutil.virtual_memory().total
    except Exception:
        return None
    # Memory limit of the cgroup (v2, then v1); "max" or a huge value means no limit
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                limit = f.read().strip()
            if limit.isdigit():
                total = min(total, int(limit))
            break
        except OSError:
            continue
    return total / (1024**3)


def warn_if_low_memory(min_gb=LOW_MEMORY_GB):
    """Warns when less than `min_gb` of RAM are available: runs killed by the kernel when they
    run out of memory otherwise only print `Killed`."""
    memory_gb = available_memory_gb()
    if memory_gb is not None and memory_gb < min_gb:
        log(
            f"Warning: only {memory_gb:.1f} GB of RAM are available, runs on large datasets may "
            f"be killed when they run out of memory."
        )
    return memory_gb


class PeakCPUMemory:
    """Cheap peak resident memory (RSS) tracker, in GB.

    Replaces `tracemalloc`, which slows down every Python allocation and does not see
    the memory allocated by torch/numpy. On Linux, the RSS high-water mark is reset at
    `start()` through `/proc/self/clear_refs`; elsewhere, the process lifetime peak is used.
    """

    def start(self):
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
        except OSError:
            pass
        return self

    @staticmethod
    def peak_gb():
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / (1024**2)  # kB -> GB
        except OSError:
            pass
        import resource

        # ru_maxrss is in bytes on macOS, and in kB on Linux
        unit = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / (1024**3)


def get_device(cfg):
    if cfg._use_cpu:
        return torch.device("cpu")

    # The device is shown at the start of the run
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def copy_directory(src_path, dest_path):
    if not os.path.isdir(src_path):
        log(f"The source path '{src_path}' does not exist or is not a directory.")
        return

    if os.path.exists(dest_path):
        log(f"The destination path '{dest_path}' already exists. Removing it for a fresh copy.")
        shutil.rmtree(dest_path)

    try:
        shutil.copytree(src_path, dest_path)
        log(f"Directory copied successfully from '{src_path}' to '{dest_path}'.")
    except Exception as e:
        log(f"An error occurred while copying the directory: {e}")


def symlink_directory(src_path, dest_path):
    src_path = src_path.rstrip("/")
    dest_path = dest_path.rstrip("/")

    if not os.path.isdir(src_path):
        log(f"The source path '{src_path}' does not exist or is not a directory.")
        return

    if os.path.islink(dest_path):
        os.remove(dest_path)
    elif os.path.exists(dest_path):
        log(f"The destination path '{dest_path}' already exists. Removing it.")
        shutil.rmtree(dest_path)

    src_path = os.path.abspath(src_path)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    os.symlink(src_path, dest_path)
    log(
        console.style(
            f"Linked {console.short_path(dest_path)} -> {console.short_path(src_path)}", "dim"
        )
    )


def get_split_to_files(cfg, base_dir):
    return {
        "train": get_all_graphs_for_dates(base_dir, cfg.dataset.train_dates),
        "val": get_all_graphs_for_dates(base_dir, cfg.dataset.val_dates),
        "test": get_all_graphs_for_dates(base_dir, cfg.dataset.test_dates),
    }


def gen_relation_onehot(rel2id):
    num_rels = len(rel2id.keys()) // 2
    max_id = max(v for v in rel2id.values() if type(v) is int)
    relvec = torch.nn.functional.one_hot(torch.arange(0, max_id), num_classes=max_id)
    rel2vec = {}
    for i in rel2id.keys():
        if type(i) is not int:
            rel2vec[i] = relvec[rel2id[i] - 1]
            rel2vec[relvec[rel2id[i] - 1]] = i
    return rel2vec


def get_indexid2msg(cfg, gather_multi_dataset=False):
    def load_file(cfg):
        indexid2msg_file = os.path.join(cfg.construction._dicts_dir, "indexid2msg.pkl")
        indexid2msg = torch.load(indexid2msg_file, weights_only=False)
        return indexid2msg

    if gather_multi_dataset:
        multi_datasets = get_multi_datasets(cfg)
        log(f"Multi-dataset order: {multi_datasets}")

        all_indexid2msg = {}
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            indexid2msg = load_file(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            indexid2msg = {str(int(k) + cumsum): v for k, v in indexid2msg.items()}
            cumsum += max_node

            # Merge the cumsumed indices and original values from all datasets
            all_indexid2msg = {**all_indexid2msg, **indexid2msg}
        return all_indexid2msg

    return load_file(cfg)


def get_split2nodes(cfg, gather_multi_dataset=False):
    def load_file(cfg):
        path = os.path.join(cfg.construction._dicts_dir, "split2nodes.pkl")
        split2nodes = torch.load(path, weights_only=False)
        return split2nodes

    multi_datasets = get_multi_datasets(cfg)
    use_multi_dataset = "none" not in cfg.construction.multi_dataset

    if gather_multi_dataset and use_multi_dataset:
        all_split2nodes = defaultdict(set)
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            split2nodes = load_file(cfg)
            indexid2msg = get_indexid2msg(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            split2nodes = {k: {str(int(e) + cumsum) for e in v} for k, v in split2nodes.items()}
            cumsum += max_node

            for k, v in split2nodes.items():
                all_split2nodes[k] |= v
        return all_split2nodes

    return load_file(cfg)


def compute_class_weights(labels, num_classes):
    """
    Compute balanced class weights for a given set of labels using PyTorch,
    and pad the weights with 0s if some classes are missing in the batch.

    Parameters:
        labels (Tensor): A 1D tensor containing class indices for each sample.
        num_classes (int): The number of unique classes.

    Returns:
        Tensor: A tensor containing the weight for each class, padded to num_classes.
    """
    # From 1-hot to label index
    labels = labels.argmax(dim=-1)

    # Count the number of instances for each class
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    total_count = len(labels)

    # Initialize weights with zeros for all classes
    class_weights = torch.zeros(num_classes, device=labels.device)

    # Avoid division by zero by checking for non-zero class counts
    non_zero_classes = class_counts > 0
    class_weights[non_zero_classes] = total_count / (num_classes * class_counts[non_zero_classes])

    return class_weights


def calculate_average_from_file(filename):
    numbers = []
    try:
        with open(filename, "r") as f:
            for line in f:
                numbers.append(float(line.strip()))
        if numbers:
            return sum(numbers) / len(numbers)
        else:
            return 1e-9
    except FileNotFoundError:
        log(f"{filename} does not exist")
        return None


def get_events_between_GPs(cur, start_time, end_time, malicious_nodes: list):
    malicious_nodes_str = ", ".join(f"'{node}'" for node in malicious_nodes)
    sql = f"SELECT * FROM event_table WHERE timestamp_rec BETWEEN '{start_time}' AND '{end_time}' AND src_index_id IN ({malicious_nodes_str}) AND dst_index_id IN ({malicious_nodes_str});"
    cur.execute(sql)
    rows = cur.fetchall()
    return rows


def get_events_between_time_range(
    cur,
    start_time,
    end_time,
):
    sql = f"SELECT * FROM event_table WHERE timestamp_rec BETWEEN '{start_time}' AND '{end_time}';"
    cur.execute(sql)
    rows = cur.fetchall()
    return rows


def generate_DAG(edges):
    node_version = {}
    for u, v, t in edges:
        if u not in node_version:
            node_version[u] = 0
        if v not in node_version:
            node_version[v] = 0

    sorted_edges = sorted(edges, key=lambda x: x[2])

    new_nodes = set()
    new_edges = []
    visited = set()
    for u, v, t in sorted_edges:
        if u == v:
            continue

        src = str(u) + "-" + str(node_version[u])
        visited.add(u)
        new_nodes.add(src)

        if v not in visited:
            dst = str(v) + "-" + str(node_version[v])
            visited.add(v)
            new_nodes.add(dst)
            new_edges.append((src, dst, {"time": int(t)}))
        else:
            dst_current = str(v) + "-" + str(node_version[v])
            dst_new = str(v) + "-" + str(node_version[v] + 1)
            node_version[v] += 1
            new_nodes.add(dst_new)
            new_edges.append((src, dst_new, {"time": int(t)}))
            new_edges.append((dst_current, dst_new, {"time": int(t)}))

    DAG = nx.DiGraph()
    DAG.add_nodes_from(list(new_nodes))
    DAG.add_edges_from(new_edges)

    return DAG, node_version


def log_dataset_stats(datasets):
    """Logs the number of graphs, and of edges and nodes per graph, of each split."""

    def row(label, dataset):
        if len(dataset) == 0:
            return [label, 0, "-", "-"]
        edges = torch.tensor([d.src.shape[0] for d in dataset], dtype=torch.float)
        nodes = torch.tensor(
            [torch.unique(d.edge_index).shape[0] for d in dataset], dtype=torch.float
        )

        def fmt(t):
            return f"{int(t.mean())}  [{int(t.min())}, {int(t.max())}]"

        return [label, len(dataset), fmt(edges), fmt(nodes)]

    train_data, val_data, test_data = datasets
    multi = max(len(train_data), len(test_data)) > 1
    rows = []
    for i, (train_graphs, val_graphs) in enumerate(zip(train_data, val_data)):
        suffix = f" {i}" if multi else ""
        rows += [row(f"train{suffix}", train_graphs), row(f"val{suffix}", val_graphs)]
    for i, test_graphs in enumerate(test_data):
        rows.append(row(f"test{f' {i}' if multi else ''}", test_graphs))
    console.table(["split", "graphs", "edges/graph  [min, max]", "nodes/graph  [min, max]"], rows)


def set_seed(cfg, seed=None):
    seed = seed or cfg.training.seed
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if cfg.training.deterministic:
        # Needs CUBLAS_WORKSPACE_CONFIG=:4096:8 on CUDA, set by the `pidsmaker` command (cli.py)
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_multi_datasets(cfg):
    # The main dataset should be always the first one
    multi_dataset = cfg.construction.multi_dataset
    multi_datasets = list(
        map(lambda x: x.strip(), multi_dataset.split("," if "," in multi_dataset else "-"))
    )
    return [cfg.dataset.name] + [d for d in multi_datasets if d != cfg.dataset.name]
