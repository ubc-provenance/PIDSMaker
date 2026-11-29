import multiprocessing
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from gensim.models.doc2vec import Doc2Vec

from pidsmaker.featurization.featurization_methods.featurization_doc2vec import doc2vec_label_fn
from pidsmaker.preprocessing.build_graph_methods.build_default_graphs import (
    _can_fork,
    get_num_workers,
)
from pidsmaker.tokenization import load_tokenizer
from pidsmaker.utils.utils import get_indexid2msg, log_tqdm


def infer_node_vector(model, tokens):
    """Normalized doc2vec vector of a node's tokens, the same whatever the nodes inferred before.

    `infer_vector` draws its negative samples from the model's shared random state, which is
    seeded here from the tokens. A node whose tokens have no characters (e.g. a process
    without path, whose name is removed by `truncate_process_name`: its label "" gives the
    tokens [""]) gets a zero vector: gensim seeds its initial vector from the joined tokens,
    and starts it from an unseeded random vector when they are empty, different on every run.
    """
    if not "".join(tokens):
        return np.zeros(model.dv.vector_size, dtype=np.float32)
    model.random.seed(zlib.crc32(" ".join(tokens).encode()))
    vector = model.infer_vector(tokens)
    return vector / np.linalg.norm(vector)


# Set in the parent process before forking the workers, to share them without copies
_STATE = {}


def _embed_chunk(items):
    """Worker: the vectors of a chunk of (indexid, msg), deduplicated by tokens within the chunk."""
    model, tokenizer, label_fn = _STATE["model"], _STATE["tokenizer"], _STATE["label_fn"]
    out, tokens2vec = [], {}
    for indexid, msg in items:
        node_type, node_label = msg[0], msg[1]
        if label_fn is not None:
            node_label = label_fn(node_type, node_label)
        tokens = tokenizer.tokenize(node_label, node_type)
        key = tuple(tokens)
        vector = tokens2vec.get(key)
        if vector is None:
            vector = tokens2vec[key] = infer_node_vector(model, tokens)
        out.append((indexid, vector))
    return out


def main(cfg):
    indexid2msg = get_indexid2msg(cfg)

    doc2vec_model_path = os.path.join(cfg.featurization._model_dir, "doc2vec_model.model")
    _STATE.update(model=Doc2Vec.load(doc2vec_model_path), tokenizer=load_tokenizer(cfg),
                  label_fn=doc2vec_label_fn(cfg))
    items = sorted(indexid2msg.items(), key=lambda item: int(item[0]))
    # The vector of a node only depends on its tokens (`infer_node_vector` seeds the inference
    # with them, and the model is not updated): the nodes are embedded by --num_workers forked
    # processes, with the same vectors as in one process
    workers = min(get_num_workers(cfg), max(1, len(items) // 1000)) if _can_fork() else 1
    chunks = [items[i:i + 5000] for i in range(0, len(items), 5000)]
    indexid2vec = {}
    if workers > 1:
        fork = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=fork) as pool:
            results = pool.map(_embed_chunk, chunks)
            for chunk in log_tqdm(results, desc="Embedding all nodes in the dataset", total=len(chunks)):
                indexid2vec.update(chunk)
    else:
        for chunk in log_tqdm(chunks, desc="Embedding all nodes in the dataset"):
            indexid2vec.update(_embed_chunk(chunk))
    _STATE.clear()
    return indexid2vec
