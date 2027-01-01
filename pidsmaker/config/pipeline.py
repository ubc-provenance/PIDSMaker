import argparse
import hashlib
import os
import pathlib
import sys
import uuid
from collections import OrderedDict
from copy import deepcopy

import yaml
from yacs.config import CfgNode as CN

from .config import (
    CLEANING_METHODS,
    DATASET_DEFAULT_CONFIG,
    DECODERS_EDGE_LEVEL,
    DECODERS_NODE_LEVEL,
    ENCODER_WRAPPERS,
    ENCODERS_CFG,
    EXPERIMENTS_CONFIG,
    FEATURIZATION_TOKENIZATIONS,
    OBJECTIVES_EDGE_LEVEL,
    OBJECTIVES_NODE_LEVEL,
    PRETRAINED_DEFAULT_TOKENIZATION,
    PRETRAINED_TOKENIZATIONS,
    REQUIRE_HETERO_FEATURES_ENCODERS,
    REQUIRE_NON_REVERSED_EDGES_ENCODERS,
    SUBSTITUTION_METHODS,
    SYNTHETIC_ATTACKS,
    TASK_ARGS,
    TASK_DEPENDENCIES,
    UNCERTAINTY_EXP_YML_FOLDER,
    Arg,
)
from .rulesets import RULES_FOLDER, get_ruleset_file, load_ruleset, ruleset_hash
from .schemas import benign_training, drops_noise_events, get_schema, get_schema_by_name


def _resources_root():
    """Folder of `config/` and `ground_truth/`: `pidsmaker/resources/` when PIDSMaker is
    installed from a wheel (see setup.py), else the root of the repository (source checkout or
    editable install)."""
    package_resources = pathlib.Path(__file__).parent.parent / "resources"
    if (package_resources / "config").is_dir():
        return package_resources.resolve()
    return pathlib.Path(__file__).parent.parent.parent.resolve()


ROOT_PROJECT_PATH = _resources_root()
ROOT_GROUND_TRUTH_DIR = os.path.join(ROOT_PROJECT_PATH, "ground_truth/")
DEFAULT_ARTIFACT_DIR = "/home/artifacts/"


def default_artifact_dir():
    """$PIDSMAKER_ARTIFACT_DIR, else /home/artifacts/ if it exists (e.g. on servers), else
    `artifacts/` in the working directory."""
    if os.environ.get("PIDSMAKER_ARTIFACT_DIR"):
        return os.environ["PIDSMAKER_ARTIFACT_DIR"]
    if os.path.isdir(DEFAULT_ARTIFACT_DIR):
        return DEFAULT_ARTIFACT_DIR
    return os.path.join(os.getcwd(), "artifacts", "")

# ================================================================================


def get_default_cfg(args):
    """
    Inits the shared cfg object with default configurations.
    """
    cfg = CN()
    cfg._artifact_dir = args.artifact_dir

    cfg._test_mode = args.test_mode
    cfg._debug = not args.wandb
    cfg._is_running_mc_dropout = False

    # Split off the special 'viz' keyword so the task validator doesn't choke on it
    force_restart_parts = [t.strip() for t in args.force_restart.split(",") if t.strip()]
    cfg._force_restart_viz = "viz" in force_restart_parts
    cfg._force_restart = ",".join(t for t in force_restart_parts if t != "viz")
    cfg._use_cpu = args.cpu
    # Opt-in: whether to persist the extra (large) artifacts the embedding
    # visualizer needs. Underscore-prefixed so it never enters the task hashes.
    cfg._save_for_viz = getattr(args, "save_for_viz", False)
    cfg._model = args.model
    cfg._tuning_mode = args.tuning_mode
    cfg._experiment = args.experiment
    cfg._tuning_file_path = args.tuning_file_path
    cfg._include_yml = None
    cfg._exp = args.exp
    cfg._tasks_set_from_cli = []
    cfg._save_graph_preprocessing = args.save_graph_preprocessing
    # Underscore-prefixed: parallelism does not change results, so it is not hashed
    cfg._num_workers = getattr(args, "num_workers", None)
    cfg._keep_best_epoch_only = getattr(args, "keep_best_epoch_only", False)
    cfg._metrics_file = getattr(args, "metrics_file", None)
    cfg._save_weights = getattr(args, "save_weights", False)
    cfg._shared_node_features = not getattr(args, "no_shared_node_features", False)
    cfg._from_weights = args.from_weights
    cfg._from_weights_path = os.path.join(ROOT_PROJECT_PATH, "weights", args.model, args.dataset)

    cfg._restart_from_scratch = args.restart_from_scratch
    if cfg._restart_from_scratch:
        cfg._run_random_seed = str(uuid.uuid4())

    # Datasets (see pidsmaker/utils/database.py)
    cfg.database = CN()
    cfg.database.datasets_dir = getattr(args, "datasets_dir", None)

    # Dataset: we simply create variables for all configurations described in the dict
    set_dataset_cfg(cfg, args.dataset)

    # Tasks: we create nested None variables for all arguments
    def create_cfg_recursive(cfg, task_args_dict: dict):
        for task, subtasks in task_args_dict.items():
            if isinstance(subtasks, dict):
                setattr(cfg, task, CN())
                task_cfg = getattr(cfg, task)
                create_cfg_recursive(task_cfg, dict(subtasks.items()))
            else:
                setattr(cfg, task, None)

    create_cfg_recursive(cfg, TASK_ARGS)

    # Experiments
    create_cfg_recursive(cfg, EXPERIMENTS_CONFIG)

    return cfg


def set_dataset_cfg(cfg, dataset):
    cfg.dataset = CN()
    cfg.dataset.name = dataset
    for attr, value in DATASET_DEFAULT_CONFIG[cfg.dataset.name].items():
        setattr(cfg.dataset, attr, value)
    # Number of node and edge types, from the dataset's schema (see `schemas.py`)
    schema = get_schema_by_name(cfg.dataset.schema)
    cfg.dataset.num_node_types = schema.num_node_types
    cfg.dataset.num_edge_types = schema.num_edge_types


def get_runtime_required_args(return_unknown_args=False, args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="Name of the model")
    parser.add_argument("dataset", type=str, help="Name of the dataset")
    parser.add_argument(
        "--force_restart",
        type=str,
        default="",
        help="The subtask or subtasks from which to restart",
    )
    parser.add_argument(
        "--restart_from_scratch",
        action="store_true",
        help="Starts pipeline in a fresh new task path",
    )
    parser.add_argument(
        "--save_for_viz",
        action="store_true",
        help="Persist the extra artifacts the embedding visualizer needs (per-epoch "
        "model checkpoints and a cached copy of the test graphs). Off by default because "
        "these are large and most runs never open the visualizer; enable it on the runs "
        "you intend to explore in the viewer.",
    )
    parser.add_argument("--wandb", action="store_true", help="Whether to submit logs to wandb")
    parser.add_argument(
        "--project", type=str, default="PIDSMaker", help="Name of the wandb project"
    )
    parser.add_argument("--exp", type=str, default="", help="Name of the experiment")
    parser.add_argument(
        "--tags",
        type=str,
        default="",
        help="Name of the tag to use. Tags are used to group runs together",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="Whether to run the framework on CPU rather than GPU"
    )
    parser.add_argument(
        "--experiment", type=str, default="none", help="The experiment yml config file"
    )
    parser.add_argument(
        "--tuning_mode",
        type=str,
        default="none",
        help="Name of the tuning mode to run the pipeline with wandb sweeps",
    )
    parser.add_argument(
        "--tuned", action="store_true", help="Whether to load the best fine-tuned hyperparameters"
    )
    parser.add_argument(
        "--tuning_file_path", default="", help="If set, use the given YML path for tuning"
    )
    parser.add_argument(
        "--datasets_dir",
        default=os.environ.get("PIDSMAKER_DATASETS_DIR"),
        help="Folder of the datasets (Parquet files, read with DuckDB), one subfolder per "
        "database. Default: $PIDSMAKER_DATASETS_DIR, else ~/.cache/pidsmaker/datasets",
    )
    parser.add_argument("--sweep_id", default="", help="ID of a wandb sweep for multi-agent runs")
    parser.add_argument(
        "--artifact_dir",
        default=default_artifact_dir(),
        help="Destination folder for generated files. Default: $PIDSMAKER_ARTIFACT_DIR, else "
        "/home/artifacts/ if it exists, else ./artifacts/",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of processes for CPU-bound preprocessing such as graph construction "
        "(default: min(8, #CPUs)). Results do not depend on it.",
    )
    parser.add_argument(
        "--no_shared_node_features",
        action="store_true",
        help="Stores node features per edge/batch instead of in a shared table rebuilt per "
        "batch (uses much more memory, for debugging; results are identical).",
    )
    parser.add_argument(
        "--keep_best_epoch_only",
        action="store_true",
        help="At the end of the pipeline, deletes the loss files, evaluation pickles and weights "
        "of all epochs except the best one (stats and plots are kept). Saves disk space, but "
        "re-running evaluation afterwards only considers the kept epoch.",
    )
    parser.add_argument(
        "--save_weights",
        action="store_true",
        help="Saves the model weights of each epoch (trained_models/model_epoch_<n>/), e.g. to "
        "publish them; with --keep_best_epoch_only, only those of the best epoch are kept.",
    )
    parser.add_argument(
        "--metrics_file",
        default=None,
        help="Writes the final metrics of the run to this JSON file: those of the best epoch, or "
        "with `--experiment=run_n_times` their mean, std, min and max over the runs (e.g. "
        "adp_score_mean, adp_score_std) and the metrics of each run.",
    )
    parser.add_argument(
        "--save_graph_preprocessing", action="store_true", help="Saves `graph_preprocessing` task on disk (heavy)."
    )
    parser.add_argument('--from_weights', action="store_true", help="Whether to load from pkl weights")
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="Whether to run the framework as in functional tests.",
    )

    # Script-specific args
    parser.add_argument("--show_attack", type=int, help="Number of attack for plotting", default=0)
    parser.add_argument("--plot_gt", type=bool, help="If we plot ground truth", default=False)

    # All args in the cfg can be also set in the arg parser from CLI
    all_args = {
        **TASK_ARGS,
        **EXPERIMENTS_CONFIG,
    }
    parser = add_cfg_args_to_parser(all_args, parser)

    try:
        args, unknown_args = parser.parse_known_args(args)
    except:
        parser.print_help()
        sys.exit(1)

    if return_unknown_args:
        return args, unknown_args
    return args


def overwrite_cfg_with_args(cfg, args):
    """
    The framework can be also parametrized using the CLI args.
    These args are priorited compared to yml file parameters.
    This function simply overwrites the cfg with the parameters
    given within args.

    To override a parameter in cfg, use a dotted style:
    ```python pidsmaker/main.py --training.seed=42```
    """
    tasks_set_from_cli = set()
    for arg, value in args.__dict__.items():
        if "." in arg and value is not None:
            tasks_set_from_cli.add(arg.split(".")[0])
            cfg_ptr = cfg
            dots = arg.split(".")
            path, attr_name = dots[:-1], dots[-1]

            for attr in path:
                cfg_ptr = getattr(cfg_ptr, attr)
            setattr(cfg_ptr, attr_name, value)

    # Tasks with args given in the CLI, which are run even if absent from the yml file
    cfg._tasks_set_from_cli = sorted(t for t in tasks_set_from_cli if t in TASK_ARGS)


def set_shortcut_variables(cfg):
    decoders = cfg.training.decoder.used_methods
    encoders = cfg.training.encoder.used_methods

    cfg._is_node_level = decoders is not None and any(
        [
            method
            for method in OBJECTIVES_NODE_LEVEL
            if method in decoders
        ]
    )

    cfg._is_hetero = encoders is not None and any(
        [
            method
            for method in REQUIRE_HETERO_FEATURES_ENCODERS
            if method in encoders
        ]
    )

    cfg._require_non_reversed_edges = encoders is not None and any(
        [
            method
            for method in REQUIRE_NON_REVERSED_EDGES_ENCODERS
            if method in encoders
        ]
    )

    # Node-level and edge-level objectives are combined at the edge level
    objectives = [o.strip() for o in decoders.split(",")] if decoders else []
    cfg._is_hybrid_loss = any(o in OBJECTIVES_NODE_LEVEL for o in objectives) and any(
        o in OBJECTIVES_EDGE_LEVEL for o in objectives
    )



def set_immutable_cfg(cfg):
    # In some hetero encoders, the reversed edges created by the TGN loader must be removed, or
    # invalid src, dst, edge triplets will exist
    if cfg._require_non_reversed_edges:
        tgn_loader_cfg = cfg.batching.intra_graph_batching.tgn_last_neighbor
        tgn_loader_cfg.fix_buggy_orthrus_TGN = True
        tgn_loader_cfg.directed = True


def uses_rules(cfg):
    """Whether attacks are detected by rules, without any model."""
    return (cfg.training.used_method or "").strip() == "rules"


def uses_captain(cfg):
    """Whether attacks are detected by CAPTAIN, whose rules have learned parameters."""
    return (cfg.training.used_method or "").strip() == "captain"


def get_ruleset_text(cfg):
    """Content of the ruleset file. It is read once per config, so that editing the file during a
    run changes neither the rules of this run nor the folders of its tasks."""
    path = get_ruleset_file(cfg.training.rules.ruleset, os.path.join(ROOT_PROJECT_PATH, "config"))
    if getattr(cfg, "_ruleset_path", None) != path:
        with open(path) as f:
            cfg._ruleset_text = f.read()
        cfg._ruleset_path = path
    return cfg._ruleset_text


def get_cleaning_methods_from_cfg(cfg):
    cleaning = getattr(cfg.construction, "cleaning", None)
    used_methods = getattr(cleaning, "used_methods", None) if cleaning is not None else None
    if used_methods is None:
        return []
    methods = [m.strip() for m in str(used_methods).split(",") if m.strip()]
    return [m for m in methods if m != "none"]


# Args added after the first releases, by task: they are removed from the hash of their task
# while they have their default value, so that the artifacts computed before they existed are
# reused. Keys are paths in the task's config: a leaf arg is removed if its value is None or the
# given default, a group of args (default `None`) if all its values are None.
UNHASHED_DEFAULT_ARGS = {
    # `drop_noise_events` is hashed only when it drops events (see `get_hashed_construction_cfg`)
    # `benign_training` only drops events of datasets with labelled attacks in train/val dates
    "construction": {
        "edge_type": "operation",
        "operations": "default",
        "drop_noise_events": False,
        "benign_training": True,
    },
    "transformation": {"merge_edges": None, "merge_edges.aggregate_attributes": False},
    # ProGrapher
    "featurization": {
        "graph2vec": {
            "wl_iterations": 4, "negative": 15, "min_count": 1, "alpha": 0.025,
            "infer_epochs": 100, "num_workers": 1,
        },
    },
    "feat_inference": {"edge_attributes": "all"},
    "batching": {
        "intra_graph_batching.tgn_last_neighbor.negative_destinations": False,
        "compact_node_ids": False,
    },
    "evaluation": {
        "save_figures": True,
        "evaluate_selected_epoch_only": False,
        "host_two_stage_evaluation": {"alpha": 3, "beta": 350, "root_attack_nodes": "", "test_end": ""},
    },
    "training": {
        # Encoders and objectives
        "encoder.gcn": {"activation": "relu", "num_layers": 2},
        "encoder.node_id_embedding": {"dim": 32, "all_nodes": False},
        "encoder.snapshot_gru": {"hidden_dim": 0, "dropout": 0.0},
        "encoder.lares": {"flow": "target_to_source", "use_node_features": False},
        "encoder.argus": {"num_layers": 2},
        "encoder.egraphsage": {"activation": "relu", "num_layers": 2, "undirected": True},
        "decoder.predict_edge_contrastive.loss": "bce",
        "decoder.predict_edge_contrastive.ap_margin": 0.8,
        "decoder.predict_edge_contrastive.neg_sampling": "shuffle_dst",
        "decoder.predict_edge_contrastive.neg_ratio": 1.0,
        "decoder.few_shot.decoder.predict_edge_contrastive.loss": "bce",
        "decoder.few_shot.decoder.predict_edge_contrastive.ap_margin": 0.8,
        "decoder.few_shot.decoder.predict_edge_contrastive.neg_sampling": "shuffle_dst",
        "decoder.few_shot.decoder.predict_edge_contrastive.neg_ratio": 1.0,
        "decoder.deep_graph_infomax": {"decoder": "none", "pca_components": 8},
        "decoder.autoencode_edge_embeddings": {"decoder": "none", "use_edge_feats": True},
        "decoder.few_shot.decoder.autoencode_edge_embeddings": {"decoder": "none", "use_edge_feats": True},
        "decoder.few_shot.decoder.deep_graph_infomax": {"decoder": "none", "pca_components": 8},
        # ShadeWatcher
        "encoder.shadewatcher": {"hidden_dims": (32, 16), "kg_dim": 32, "kg_neg_ratio": 2, "kg_margin": 1.0},
        "decoder.predict_edge_contrastive.inner_product.negate": False,
        "decoder.few_shot.decoder.predict_edge_contrastive.inner_product.negate": False,
        # Rule-based detection
        "rules": None,
        # CAPTAIN
        "captain": None,
        # ProGrapher
        "encoder.textrcnn": {"sequence_length": 128, "num_layers": 5, "rnn_type": "lstm"},
        "decoder.predict_snapshot_embedding": {"decoder": "none", "top_k": 0},
        "decoder.few_shot.decoder.predict_snapshot_embedding": None,
    },
}


def _all_none(value):
    if isinstance(value, dict):
        return all(_all_none(v) for v in value.values())
    return value is None


def _is_default(value, default):
    """Whether an arg (or a group of args) is unset or at its default value."""
    if isinstance(value, dict):
        if _all_none(value):
            return True
        if not isinstance(default, dict):
            return False
        return all(
            _is_default(v, default[k]) if k in default else _all_none(v) for k, v in value.items()
        )
    return value is None or str(value).strip() == str(default)


def strip_unhashed_defaults(task, task_cfg):
    """Copy of a task's config without the args of `UNHASHED_DEFAULT_ARGS` at their default."""
    args = UNHASHED_DEFAULT_ARGS.get(task)
    if not args:
        return task_cfg
    task_cfg = deepcopy(dict(task_cfg))
    for path, default in args.items():
        *parents, key = path.split(".")
        node = task_cfg
        for parent in parents:
            node = node.get(parent) if isinstance(node, dict) else None
        if not isinstance(node, dict) or key not in node:
            continue
        if _is_default(node[key], default):
            del node[key]
    return task_cfg


def get_hashed_construction_cfg(cfg):
    """Construction args that define the hash of its folder.

    Without cleaning, `construction.cleaning` is ignored so that graphs built before cleaning
    existed are reused. Otherwise, only the args of the used cleaning methods are hashed, sorted
    as their order has no effect.
    """
    hashed = {k: v for k, v in cfg.construction.items() if k != "cleaning"}
    # Only the labels of the dataset's node types have an effect
    node_types = set(get_schema(cfg).node_type_names)
    hashed["node_label_features"] = {
        k: v for k, v in cfg.construction.node_label_features.items() if k in node_types
    }
    # Only datasets with noise events (e.g. OPTC_NET) are affected by `drop_noise_events`
    hashed["drop_noise_events"] = drops_noise_events(cfg.construction) and bool(
        get_schema(cfg).noise_events_sql
    )
    # Only datasets with event labels are affected by `benign_training`
    hashed["benign_training"] = benign_training(cfg.construction) or not get_schema(cfg).label_column
    methods = sorted(set(get_cleaning_methods_from_cfg(cfg)))
    if methods:
        cleaning = cfg.construction.cleaning
        hashed["cleaning"] = {"used_methods": ",".join(methods)}
        for method in methods:
            method_args = getattr(cleaning, method, None)
            if isinstance(method_args, dict) and len(method_args) > 0:
                hashed["cleaning"][method] = {f"{method}.{k}": v for k, v in method_args.items()}
    return hashed


# Args logged when a task starts: its main choices, which differ between systems and runs (not
# the args that never change, nor those specific to a method). Rows of (name, path) pairs, where
# `{arg}` in a path stands for each of the methods used by `arg` (e.g. each objective).
TASK_SUMMARY_ARGS = {
    "construction": [[("time_window_size", "time_window_size")]],
    "transformation": [[("used_methods", "used_methods")]],
    "featurization": [
        [
            ("used_method", "used_method"),
            ("emb_dim", "emb_dim"),
            ("epochs", "epochs"),
            ("tokenization", "tokenization.used_method"),
        ]
    ],
    "feat_inference": [],
    "batching": [
        [("node_features", "node_features"), ("edge_features", "edge_features")],
        [
            ("global_batching", "global_batching.used_method"),
            ("intra_graph_batching", "intra_graph_batching.used_methods"),
            ("inter_graph_batching", "inter_graph_batching.used_method"),
        ],
    ],
    "training": [
        [
            ("num_epochs", "num_epochs"),
            ("patience", "patience"),
            ("lr", "lr"),
            ("weight_decay", "weight_decay"),
            ("node_hid_dim", "node_hid_dim"),
            ("node_out_dim", "node_out_dim"),
            ("grad_accumulation", "grad_accumulation"),
        ],
        [("ruleset", "rules.ruleset"), ("tag_reset", "rules.tag_reset")],
        [
            ("event_details", "captain.event_details"),
            ("process_ids", "captain.process_ids"),
            ("attenuation", "captain.attenuation"),
            ("decay", "captain.decay"),
        ],
        [
            ("encoder", "encoder.used_methods"),
            ("objective", "decoder.used_methods"),
            ("decoder", "decoder.{decoder.used_methods}.decoder"),
        ],
    ],
    "evaluation": [
        [("best_model_selection", "best_model_selection"), ("used_method", "used_method")],
        [("threshold_method", "{used_method}.threshold_method")],
    ],
    "triage": [[("used_method", "used_method")]],
}


def summarize_task_args(cfg, task):
    """Rows of (name, value) of the main args of `task` (see `TASK_SUMMARY_ARGS`), among those
    that define its hash, so that the args of the methods that are not used are not shown."""
    task_cfg = get_hashed_construction_cfg(cfg) if task == "construction" else getattr(cfg, task)
    task_cfg = strip_unhashed_defaults(task, task_cfg)

    def get(path):
        node = task_cfg
        for key in path.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        return node

    def values(path):
        """Values of `path`, for each method of its `{arg}` (e.g. one per objective)."""
        if "{" not in path:
            return [get(path)]
        start, end = path.index("{"), path.index("}")
        methods = get(path[start + 1 : end])
        if not isinstance(methods, str):
            return []
        return [
            value
            for method in methods.split(",")
            for value in values(path[:start] + method.strip() + path[end + 1 :])
        ]

    rows = []
    for row in TASK_SUMMARY_ARGS.get(task, []):
        items = []
        for name, path in row:
            found = [v for v in values(path) if v is not None and not isinstance(v, dict)]
            if found:
                parts = [p.strip() for v in found for p in str(v).split(",")]
                items.append((name, ", ".join(dict.fromkeys(parts))))
        if items:
            rows.append(items)
    return rows


def set_task_paths(cfg, subtask_concat_value=None):
    subtask_to_hash = {}
    # Directories common to all tasks
    for task in TASK_ARGS:
        task_cfg = getattr(cfg, task)
        if task == "construction":
            task_cfg = get_hashed_construction_cfg(cfg)
        task_cfg = strip_unhashed_defaults(task, task_cfg)
        restart_values = flatten_arg_values(task_cfg)

        _spider_pretrain_datasets = (
            cfg.featurization.used_method == "pretrained"
            and getattr(cfg.featurization.pretrained, "pretrain_datasets", None)
        )

        # Normalize pretrain_datasets order so the hash is the same
        # regardless of how the user lists the datasets in the config.
        if task == "featurization":
            restart_values = [
                f"pretrain_datasets={','.join(sorted(v.split('=', 1)[1].split(',')))}"
                if isinstance(v, str) and v.startswith("pretrain_datasets=")
                else v
                for v in restart_values
            ]

        # For featurization tasks downstream of featurization (e.g. feat_inference),
        # all input datasets share the same directory (the pretrain_datasets path),
        # so the hash must encode which input dataset was used to avoid collisions.
        if _spider_pretrain_datasets and task == "feat_inference":
            restart_values = [f"input_dataset={cfg.dataset.name}"] + restart_values

        if task == "construction":  # to restart from beginning if train dates are changed
            restart_values += cfg.dataset.train_dates
            # The version of the dataset when its files changed since the first release, so that
            # graphs built from another version are not reused (none for version 1: same hashes)
            from pidsmaker.datasets import run_dataset_version

            dataset_version = run_dataset_version(cfg)
            if dataset_version > 1:
                restart_values += [f"dataset_version={dataset_version}"]
            if (
                cfg._restart_from_scratch
            ):  # to start from a brand new folder, we generate a random id to add to the hash
                restart_values += [cfg._run_random_seed]
        if task == "training" and uses_rules(cfg):  # to run the detection again if they are edited
            restart_values += [
                f"ruleset_hash={ruleset_hash(get_ruleset_text(cfg))}",
                f"local_networks={getattr(cfg.dataset, 'local_networks', [])}",
            ]
        if subtask_concat_value is not None:
            if task == subtask_concat_value["subtask"]:
                restart_values += [subtask_concat_value["concat_value"]]

        clean_hash_args = [
            "".join([c for c in str(arg) if c not in set(" []\"'")])
            for arg in restart_values
            if not arg.startswith("_")
        ]
        final_hash_string = ",".join(clean_hash_args)
        final_hash_string = hashlib.sha256(final_hash_string.encode("utf-8")).hexdigest()

        subtask_to_hash[task] = final_hash_string

    # Then, for each subtask, we want its unique hash to also depend from its previous dependencies' hashes.
    # For example, if I run the same subtask A two times, with two different subtasks B and C, the results
    # would be different and would be stored in the same folder A if we don't consider the hash of B and C.
    for task in TASK_ARGS:
        task_cfg = getattr(cfg, task)
        deps = sorted(list(get_dependees(task, TASK_DEPENDENCIES, set())))

        # When pretrain_datasets is set for SPIDER, the pretrained model is
        # independent of the input dataset.  The only truly dataset-specific entry in
        # subtask_to_hash is "construction" (it includes cfg.dataset.train_dates).
        # Exclude it from featurization so the pretrained model is shared across input
        # datasets.  Downstream tasks (feat_inference, batching, ...) embed and train on
        # the graphs of the input dataset, so they keep it: otherwise, graphs built with
        # other construction args (cleaning, time windows, ...) would reuse stale results.
        if (
            cfg.featurization.used_method == "pretrained"
            and getattr(cfg.featurization.pretrained, "pretrain_datasets", None)
            and task == "featurization"
        ):
            deps = [d for d in deps if d != "construction"]

        deps_hash = "".join([subtask_to_hash[dep] for dep in deps])

        final_hash_string = deps_hash + subtask_to_hash[task]
        final_hash_string = hashlib.sha256(final_hash_string.encode("utf-8")).hexdigest()

        if task in ["construction", "transformation", "featurization", "feat_inference"]:
            # When pretrain_datasets is set for SPIDER, featurization and feat_inference
            # are grouped under a shared directory named after the sorted pretrain_datasets
            # (instead of cfg.dataset.name).  featurization itself has no input-dataset
            # component in its hash.  feat_inference encodes the input dataset in its hash
            # (added above), so different inputs remain distinct.
            dataset_dir = cfg.dataset.name
            if (
                cfg.featurization.used_method == "pretrained"
                and getattr(cfg.featurization.pretrained, "pretrain_datasets", None)
                and (task == "featurization" or "featurization" in deps)
            ):
                datasets = sorted(
                    d.strip()
                    for d in cfg.featurization.pretrained.pretrain_datasets.split(",")
                )
                dataset_dir = "+".join(datasets)

            task_cfg._task_path = os.path.join(
                cfg._artifact_dir, task, dataset_dir, task, final_hash_string
            )
        else:
            task_cfg._task_path = os.path.join(
                cfg._artifact_dir, task, task, final_hash_string, cfg.dataset.name
            )

        # The directory to save logs related to the preprocessing task
        task_cfg._logs_dir = os.path.join(task_cfg._task_path, "logs/")
        os.makedirs(task_cfg._logs_dir, exist_ok=True)

    # Preprocessing paths
    cfg.construction._graphs_dir = os.path.join(cfg.construction._task_path, "nx/")
    cfg.construction._tw_labels = os.path.join(cfg.construction._task_path, "tw_labels/")
    cfg.construction._node_id_to_path = os.path.join(
        cfg.construction._task_path, "node_id_to_path/"
    )
    cfg.construction._dicts_dir = os.path.join(cfg.construction._task_path, "indexid2msg/")
    cfg.construction._mimicry_dir = os.path.join(cfg.construction._task_path, "mimicry/")
    cfg.construction._magic_dir = os.path.join(cfg.construction._task_path, "magic/")
    cfg.construction._magic_graphs_dir = os.path.join(cfg.construction._magic_dir, "dgl_graphs/")

    cfg.transformation._graphs_dir = os.path.join(cfg.transformation._task_path, "nx/")

    # Featurization paths
    cfg.featurization._model_dir = os.path.join(cfg.featurization._task_path, "stored_models/")
    cfg.featurization.temporal_rw._random_walk_dir = os.path.join(
        cfg.featurization._task_path, "random_walks/"
    )
    cfg.featurization.temporal_rw._random_walk_corpus_dir = os.path.join(
        cfg.featurization.temporal_rw._random_walk_dir, "random_walk_corpus/"
    )
    cfg.featurization.alacarte._random_walk_dir = os.path.join(
        cfg.featurization._task_path, "random_walks/"
    )
    cfg.featurization.alacarte._random_walk_corpus_dir = os.path.join(
        cfg.featurization.alacarte._random_walk_dir, "random_walk_corpus/"
    )
    cfg.featurization.alacarte._vec_graphs_dir = os.path.join(
        cfg.featurization._task_path, "vectorized/"
    )

    cfg.feat_inference._edge_embeds_dir = os.path.join(
        cfg.feat_inference._task_path, "edge_embeds/"
    )
    cfg.feat_inference._model_dir = os.path.join(cfg.feat_inference._task_path, "stored_models/")

    # Detection paths
    cfg.batching._preprocessed_graphs_dir = os.path.join(
        cfg.batching._task_path, "preprocessed_graphs/"
    )

    cfg.training._trained_models_dir = os.path.join(cfg.training._task_path, "trained_models/")
    cfg.training._edge_losses_dir = os.path.join(cfg.training._task_path, "edge_losses/")
    cfg.training._magic_dir = os.path.join(cfg.training._task_path, "magic/")
    cfg.evaluation._precision_recall_dir = os.path.join(
        cfg.evaluation._task_path, "precision_recall_dir/"
    )
    cfg.evaluation._uncertainty_exp_dir = os.path.join(
        cfg.evaluation._task_path, "uncertainty_exp/"
    )
    cfg.evaluation.queue_evaluation._precision_recall_dir = os.path.join(
        cfg.evaluation._task_path, "precision_recall_dir/"
    )
    cfg.evaluation.queue_evaluation._queues_dir = os.path.join(
        cfg.evaluation._task_path, "queues_dir/"
    )
    cfg.evaluation.queue_evaluation._predicted_queues_dir = os.path.join(
        cfg.evaluation._task_path, "predicted_queues_dir/"
    )
    cfg.evaluation.queue_evaluation._kairos_dir = os.path.join(
        cfg.evaluation._task_path, "kairos_dir/"
    )
    cfg.evaluation._results_dir = os.path.join(cfg.evaluation._task_path, "results/")

    # Ground Truth paths
    cfg._ground_truth_dir = os.path.join(
        ROOT_GROUND_TRUTH_DIR, cfg.evaluation.ground_truth_version + "/"
    )

    # Triage paths
    cfg.triage._tracing_graph_dir = os.path.join(cfg.triage._task_path, "tracing_graphs")


def validate_yml_file(yml_file: str, dictionary: dict):
    with open(yml_file, "r") as file:
        user_config = yaml.safe_load(file)

    def validate_config(user_config, tasks, path=None):
        if path is None:
            path = []
        if not user_config:
            raise ValueError(f"Config at {' > '.join(path)} is empty but should not be.")

        for key, sub_tasks in tasks.items():
            if key in user_config:
                sub_config = user_config[key]
                if isinstance(sub_tasks, dict):
                    validate_config(sub_config, sub_tasks, path + [key])
                else:
                    if sub_config is None:
                        raise ValueError(
                            f"Parameter '{' > '.join(path + [key])}' should not be None."
                        )
                    expected_type = sub_tasks.type

                    if not isinstance(sub_config, expected_type):
                        raise TypeError(
                            f"Parameter '{' > '.join(path + [key])}' should be of type {expected_type.__name__}, found {type(sub_config)}."
                        )

                    expected_vals = sub_tasks.vals
                    if expected_vals is not None:
                        user_literal_str = list(map(lambda x: x.strip(), sub_config.split(",")))
                        for e in user_literal_str:
                            if e not in expected_vals:
                                raise ValueError(
                                    f"Invalid argument {key} with value {e}. Expected values: {expected_vals}"
                                )

    validate_config(user_config, dictionary)


def check_args(args):
    config_root = os.path.join(ROOT_PROJECT_PATH, "config")
    available_models = set()
    for root, _, files in os.walk(config_root):
        if os.path.relpath(root, config_root) == RULES_FOLDER:
            continue  # rulesets, not systems
        for f in files:
            if f.endswith(".yml"):
                available_models.add(f[:-4])
    if args.model not in available_models:
        raise ValueError(
            f"Unknown model {args.model}. Available models are {sorted(available_models)}"
        )

    available_datasets = DATASET_DEFAULT_CONFIG.keys()
    if args.dataset not in available_datasets:
        raise ValueError(
            f"Unknown dataset {args.dataset}. Available datasets are {available_datasets}"
        )


def get_yml_file(filename, folder=""):
    # Explicit folder, or a relative path embedded in filename → use as-is.
    if folder or "/" in filename:
        return os.path.join(ROOT_PROJECT_PATH, "config", folder, f"{filename}.yml")

    # Bare name → prefer config/<filename>.yml, otherwise search recursively
    # so files organized into subfolders (e.g. config/pretrained/cybergfm/) are
    # invokable by name alone.
    config_root = os.path.join(ROOT_PROJECT_PATH, "config")
    top_level = os.path.join(config_root, f"{filename}.yml")
    if os.path.exists(top_level):
        return top_level

    target = f"{filename}.yml"
    matches = []
    for root, _, files in os.walk(config_root):
        if target in files:
            matches.append(os.path.join(root, target))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        rels = sorted(os.path.relpath(m, config_root) for m in matches)
        raise ValueError(
            f"Ambiguous yml name '{filename}': found in {rels}. "
            f"Disambiguate by passing the path (e.g. 'subfolder/{filename}')."
        )
    return top_level  # not found — caller will raise FileNotFoundError with this path


def merge_cfg_and_check_syntax(cfg, yml_file, syntax_check=TASK_ARGS):
    user_config = CN(load_yml_file_recursive(yml_file, syntax_check=syntax_check))
    cfg.merge_from_other_cfg(user_config)
    return cfg


# {(yml_file, id(syntax_check)): (syntax_check, [(file, mtime) of yml_file and its includes], config)}
_YML_CACHE = {}


def load_yml_file_recursive(yml_file, syntax_check=TASK_ARGS):
    """Loads and validates a yml config file, merged with the files it includes.

    The config is loaded again before each task (to check which tasks should restart), so results
    are cached until one of the files is modified. A copy is returned, which callers can modify.
    """
    key = (os.path.abspath(yml_file), id(syntax_check))
    cached = _YML_CACHE.get(key)
    if cached is not None:
        check, files, config = cached
        if check is syntax_check and all(os.path.getmtime(f) == mtime for f, mtime in files):
            return deepcopy(config)

    files = []
    config = _load_yml_file_recursive(yml_file, syntax_check, files)
    _YML_CACHE[key] = (syntax_check, files, config)
    return deepcopy(config)


def _load_yml_file_recursive(yml_file, syntax_check, files):
    files.append((os.path.abspath(yml_file), os.path.getmtime(yml_file)))
    validate_yml_file(yml_file, syntax_check)
    with open(yml_file, "r") as file:
        user_config = yaml.safe_load(file)
    if "_include_yml" in user_config:
        includes = user_config["_include_yml"]
        if isinstance(includes, str):
            includes = [includes]
        merged_base = {}
        for inc in includes:
            inc_config = _load_yml_file_recursive(get_yml_file(inc), syntax_check, files) or {}
            merged_base = deep_merge_dicts(merged_base, inc_config)
        user_config = deep_merge_dicts(merged_base, user_config)
    return user_config


def deep_merge_dicts(target, source):
    for k, v in source.items():
        target[k] = (
            deep_merge_dicts(target[k], v)
            if isinstance(v, dict) and isinstance(target.get(k), dict)
            else v
        )
    return target


def get_yml_cfg(args):
    # Checks that CLI args are OK
    check_args(args)

    # Inits with default configurations
    cfg = get_default_cfg(args)

    # Checks that all configurations are valid and merge yml file to cfg
    yml_file = get_yml_file(args.model)
    merge_cfg_and_check_syntax(cfg, yml_file)

    # Overrides with best hyperparameters
    if args.tuned:
        tuning_file = "orthrus" if args.model == "orthrus_fixed" else args.model
        if args.model == "orthrus_fixed" and args.dataset == "CLEARSCOPE_E3":  # speciifc case
            tuning_file = args.model
        tuned_yml_file = get_yml_file(
            f"tuned_{tuning_file}", folder=f"tuned_baselines/{cfg.dataset.name.lower()}/"
        )
        merge_cfg_and_check_syntax(cfg, tuned_yml_file)

    # Same for experiments
    exp_yml_file = get_yml_file(os.path.join(UNCERTAINTY_EXP_YML_FOLDER, args.experiment))
    merge_cfg_and_check_syntax(cfg, exp_yml_file, syntax_check=EXPERIMENTS_CONFIG)

    # Overwrites args to the cfg
    overwrite_cfg_with_args(cfg, args)

    # Here we create some variables based on parameters for easier usage
    set_shortcut_variables(cfg)

    # In some cases, we want some parameters to be fixed and unchanged
    set_immutable_cfg(cfg)

    # Based on the defined restart args, computes a unique path on disk
    # to store the files of each task
    set_task_paths(cfg)

    # Calculates which subtasks have to be re-executed
    set_subtasks_to_restart(yml_file, cfg)

    # Yield errors if some combinations of parameters are not possible
    check_edge_cases(cfg)

    # Fail fast if the selected ground truth has no file for this dataset
    from pidsmaker.utils.labelling import ensure_ground_truth_available

    ensure_ground_truth_available(cfg)

    return cfg


def check_edge_cases(cfg):
    """
    We want to check all errors prior to running the framework here.
    Yield EnvironmentError to be handled in tests.
    """
    if uses_rules(cfg) or uses_captain(cfg):
        if uses_rules(cfg):
            check_rules(cfg)
        else:
            check_captain(cfg)
        check_tokenization(cfg)
        check_cleaning(cfg)
        check_evaluation(cfg)
        check_triage(cfg)
        return

    decoders = cfg.training.decoder.used_methods
    use_tgn_neigh_loader = "tgn_last_neighbor" in cfg.batching.intra_graph_batching.used_methods
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    use_rcaid_pseudo_graph = "rcaid_pseudo_graph" in cfg.transformation.used_methods

    if use_tgn_neigh_loader:
        if use_rcaid_pseudo_graph:
            raise ValueError(
                "Cannot use TGN with RCaid pseudo graph transformation. Edge timestamps are ignored with this transformation."
            )
        if not use_tgn:
            raise ValueError("Couldn't use `tgn_last_neighbor` without `tgn` as encoder.")

    edge_features = [f.strip() for f in (cfg.batching.edge_features or "").split(",")]
    edge_type = (cfg.construction.edge_type or "operation").strip()
    base_schema = get_schema_by_name(cfg.dataset.schema)
    if edge_type not in base_schema.edge_type_choices:
        raise ValueError(
            f"Invalid `construction.edge_type={edge_type}` for {cfg.dataset.name}: expected one of "
            f"{base_schema.edge_type_choices} (schema `{base_schema.name}`)."
        )
    schema = get_schema(cfg)
    encoders = cfg.training.encoder.used_methods
    if use_tgn and ("node_id_embedding" in encoders or "snapshot_gru" in encoders):
        raise ValueError("Encoders `node_id_embedding` and `snapshot_gru` cannot be used with `tgn`.")
    if "node_id_embedding" in encoders and cfg.training.encoder.node_id_embedding.all_nodes:
        objectives = [o.strip() for o in decoders.split(",")]
        node_level = [o for o in objectives if o in OBJECTIVES_NODE_LEVEL]
        if node_level or cfg.training.fuse_duplicate_edges_training:
            raise ValueError(
                "`node_id_embedding.all_nodes` embeds all the nodes of the dataset in every graph: it "
                f"requires edge-level objectives (got {node_level}) and no `fuse_duplicate_edges_training`."
            )
    if "predict_node_type" in decoders:
        from pidsmaker.utils.data_utils import get_selected_node_features

        if "node_type" in get_selected_node_features(cfg):
            raise ValueError(
                "Objective `predict_node_type` predicts the node type, so the node type cannot be a "
                "node feature (the label would be given as input). Remove `node_type` from "
                "`batching.node_features` (with `featurization.used_method: only_type`, select "
                "another feature such as `edges_distribution`)."
            )
    if "predict_node_type" in decoders and schema.num_node_types < 2:
        raise ValueError(
            f"Objective `predict_node_type` needs at least two node types, but {cfg.dataset.name} "
            f"has a single node type ({schema.node_type_names[0]}). Use an edge-level objective "
            "(e.g. `predict_edge_type` with `construction.edge_type`)."
        )
    if "predict_process_tag" in decoders and "subject" not in schema.node_type_names:
        raise ValueError(
            f"Objective `predict_process_tag` predicts the executable of processes (`subject` nodes), "
            f"but {cfg.dataset.name} has none (node types: {', '.join(schema.node_type_names)})."
        )
    if "edge_type_triplet" in edge_features and not schema.supports_edge_type_triplets:
        raise ValueError(
            f"Edge feature `edge_type_triplet` is not implemented for {cfg.dataset.name} "
            f"(schema `{schema.name}`)."
        )
    if cfg._is_hetero and not schema.supports_hetero:
        raise ValueError(
            f"Hetero encoders are not implemented for {cfg.dataset.name} (schema `{schema.name}`)."
        )

    if cfg._require_non_reversed_edges and "undirected" in cfg.transformation.used_methods:
        used = [e for e in REQUIRE_NON_REVERSED_EDGES_ENCODERS if e in cfg.training.encoder.used_methods]
        raise ValueError(
            f"Encoder(s) {used} do not support the `undirected` transformation: reversed edges "
            "create (source type, edge type, destination type) triplets unknown to the encoder."
        )

    if cfg._is_hetero and "edge_type_triplet" in edge_features:
        raise ValueError("Hetero encoders do not support the `edge_type_triplet` edge feature.")

    global_batching = cfg.batching.global_batching
    if (global_batching.used_method or "none").strip() == "minutes":
        step = global_batching.global_batching_batch_size or global_batching.global_batching_batch_size_inference
        if step and step > cfg.construction.time_window_size:
            raise ValueError(
                f"With `global_batching.used_method=minutes`, graphs of `construction.time_window_size` "
                f"({cfg.construction.time_window_size}) minutes are built every `global_batching_batch_size` "
                f"({step}) minutes: a step larger than the window drops the events between windows."
            )

    if "time_encoding" in edge_features and not use_tgn:
        raise ValueError("Edge feature `time_encoding` is only available if `tgn` is used as encoder.")

    if use_tgn:
        if not use_tgn_neigh_loader:
            raise ValueError("Couldn't use `tgn` as encoder without `tgn_last_neighbor` as loader.")
        if cfg.batching.inter_graph_batching.used_method != "none":
            raise ValueError("TGN-based encoders do not support inter graph batching yet.")

    transformations = [t.strip() for t in cfg.transformation.used_methods.split(",")]
    if "undirected" in transformations and "dag" in transformations[transformations.index("undirected"):]:
        raise ValueError(
            "Cannot apply the `dag` transformation after `undirected`: all edges of undirected graphs "
            "are in cycles and would be removed."
        )

    if cfg.training_loop.run_evaluation == "best_epoch" and not cfg.training.decoder.use_few_shot:
        raise ValueError(
            "`training_loop.run_evaluation=best_epoch` requires `training.decoder.use_few_shot=True`, "
            "as the best epoch is selected with the few-shot validation score. Use `each_epoch`."
        )

    if use_rcaid_pseudo_graph:
        if cfg.featurization.used_method.strip() == "flash":
            raise ValueError(
                "Cannot use the `flash` featurization with the `rcaid_pseudo_graph` transformation, "
                "as edge labels are removed in the pseudo graph."
            )
        if "predict_edge_type" in decoders:
            raise ValueError(
                "Cannot predict edge type as it is removed in the pseudo graph transformation"
            )

    check_tokenization(cfg)
    check_cleaning(cfg)

    if cfg.featurization.used_method == "fasttext":
        if cfg.featurization.fasttext.use_pretrained_fb_model:
            emb_dim = cfg.featurization.emb_dim
            if emb_dim != 300:
                raise ValueError(
                    f"Invalid `emb_dim={emb_dim}`, should be set to 300 if `use_pretrained_fb_model=True`."
                )

    if "reconstruct_masked_features" in decoders or "predict_masked_struct" in decoders:
        if cfg.evaluation.node_evaluation.threshold_method != "magic":
            raise ValueError("These decoders are only working with magic thresholding yet.")

    if cfg.training.decoder.use_few_shot:
        if cfg.transformation.used_methods not in SYNTHETIC_ATTACKS.keys():
            raise ValueError(
                "Few-shot mode requires an attack generation method within `transformation.used_methods`"
            )

    multi_dataset = cfg.construction.multi_dataset
    use_multi_dataset = multi_dataset and ("none" not in multi_dataset)
    if cfg.featurization.multi_dataset_training and use_multi_dataset:
        method = cfg.featurization.used_method.strip()
        if method not in ["word2vec", "fasttext", "hierarchical_hashing", "only_type", "pretrained"]:
            raise NotImplementedError(f"Multi-dataset mode not implemented for method {method}")
    if cfg.featurization.multi_dataset_training or cfg.batching.multi_dataset_training:
        if not use_multi_dataset:
            raise ValueError(
                "Using multi-dataset mode requires setting `preprocessing.construction.multi_dataset`"
            )

    if cfg.evaluation.used_method == "edge_evaluation":
        if cfg._is_node_level and not cfg._is_hybrid_loss:
            raise ValueError("Edge evaluation not implemented for node-level detection.")

    check_featurization(cfg)
    check_batching(cfg)
    check_encoders(cfg)
    check_objectives(cfg)
    check_evaluation(cfg)
    check_triage(cfg)


def check_rules(cfg):
    """Checks the ruleset and the args of the rule-based detection, which has no model."""
    ruleset = load_ruleset(get_ruleset_text(cfg))
    if cfg.training.rules.tag_reset is None:
        raise ValueError("Missing `training.rules.tag_reset`.")

    if not ruleset.applicable_to(get_schema(cfg)).rules:
        raise ValueError(
            f"No rule of `training.rules.ruleset={cfg.training.rules.ruleset}` applies to "
            f"{cfg.dataset.name}, whose events have other types or attributes. Use `rules` on "
            "provenance datasets and `rules_network` on network datasets, or write a ruleset."
        )
    check_inputs_of_rules(cfg)


def check_captain(cfg):
    """Checks the args of CAPTAIN, which has no model."""
    missing = [arg for arg, value in cfg.training.captain.items() if value is None]
    if missing:
        raise ValueError(f"Missing args of `training.captain`: {', '.join(missing)}.")
    if cfg.dataset.schema != "darpa_tc":
        raise ValueError(
            f"CAPTAIN requires the system calls of a DARPA TC dataset, found {cfg.dataset.name}."
        )
    evaluation = (cfg.evaluation.used_method or "").strip()
    if evaluation in ("edge_evaluation", "queue_evaluation"):
        raise ValueError(
            f"CAPTAIN scores nodes: `evaluation.used_method={evaluation}` needs edges."
        )
    check_inputs_of_rules(cfg)


def check_inputs_of_rules(cfg):
    """Rules read the original events, and no features."""
    method = cfg.training.used_method.strip()
    if cfg.transformation.used_methods.strip() != "none":
        raise ValueError(
            f"Rules follow the events as they happened: `training.used_method={method}` requires "
            f"`transformation.used_methods=none`, found `{cfg.transformation.used_methods}`."
        )
    if cfg.featurization.used_method.strip() != "none":
        raise ValueError(
            f"Rules do not use features: `training.used_method={method}` requires "
            f"`featurization.used_method=none`, found `{cfg.featurization.used_method}`."
        )


# Featurization methods whose args are checked, with the args that are not read
FEATURIZATION_UNUSED_ARGS = {
    "word2vec": ["epochs", "alpha"],
    "doc2vec": ["epochs"],
    "fasttext": [],
    "alacarte": ["epochs"],
    "temporal_rw": ["epochs"],
    "flash": [],
}


def check_featurization(cfg):
    """Checks that the args of the used featurization method are set."""
    method = cfg.featurization.used_method.strip()
    if method == "none":
        raise ValueError(
            "`featurization.used_method=none` requires `training.used_method=rules` or `captain`."
        )
    if method not in FEATURIZATION_UNUSED_ARGS:
        return
    method_cfg = getattr(cfg.featurization, method)
    missing = [
        arg
        for arg, value in method_cfg.items()
        if not arg.startswith("_")
        and value is None
        and arg not in FEATURIZATION_UNUSED_ARGS[method]
    ]
    if missing:
        raise ValueError(
            f"Missing arguments of the `{method}` featurization: "
            + ", ".join(f"featurization.{method}.{arg}" for arg in missing)
            + ". Set them in the config (default values are in default.yml) or in the CLI."
        )


def check_batching(cfg):
    """Checks that the args of the used batching methods are set."""
    batching = cfg.batching
    required = []
    intra = [m.strip() for m in (batching.intra_graph_batching.used_methods or "none").split(",")]
    if "edges" in intra:
        required.append("intra_graph_batching.edges.intra_graph_batch_size")
    if "tgn_last_neighbor" in intra:
        required += [
            "intra_graph_batching.tgn_last_neighbor.tgn_neighbor_size",
            "intra_graph_batching.tgn_last_neighbor.tgn_neighbor_n_hop",
        ]
    if (batching.inter_graph_batching.used_method or "none").strip() != "none":
        required.append("inter_graph_batching.inter_graph_batch_size")

    missing = []
    for arg in required:
        ptr = batching
        for attr in arg.split("."):
            ptr = getattr(ptr, attr, None)
        if ptr is None:
            missing.append(arg)
    if missing:
        raise ValueError(
            "Missing arguments of the batching: "
            + ", ".join(f"batching.{arg}" for arg in missing)
            + ". Set them in the config (default values are in default.yml) or in the CLI."
        )


# Encoder args that are not read by the encoders
UNUSED_ENCODER_ARGS = {
    "tgn": ["mode"],
    "gat": ["flow"],
    "magic_gat": ["alpha_l"],
    "hetero_graph_transformer": ["activation"],
}


def check_encoders(cfg):
    """Checks that the args of the encoders in `training.encoder.used_methods` are set.
    Boolean args are optional (unset means False)."""
    encoders = cfg.training.encoder.used_methods
    if encoders is None:
        raise ValueError("Missing `training.encoder.used_methods`.")

    methods = [e.strip() for e in encoders.replace("-", ",").split(",")]
    base_encoders = [m for m in methods if m not in ENCODER_WRAPPERS]
    if len(base_encoders) != 1:
        raise ValueError(
            f"`training.encoder.used_methods={encoders}` should contain exactly one encoder "
            f"(found {base_encoders}), optionally combined with {ENCODER_WRAPPERS}. "
            "Use `none` for a single linear layer."
        )

    tgn_cfg = cfg.training.encoder.tgn
    if "tgn" in methods and tgn_cfg.use_memory and tgn_cfg.use_node_feats_in_gnn:
        if not cfg.batching.intra_graph_batching.tgn_last_neighbor.fix_buggy_orthrus_TGN:
            raise ValueError(
                "`training.encoder.tgn.use_memory` with `use_node_feats_in_gnn` requires "
                "`batching.intra_graph_batching.tgn_last_neighbor.fix_buggy_orthrus_TGN=True`: "
                "otherwise, node features are not aligned with the memory of the TGN nodes."
            )
    if "tgn" in methods and tgn_cfg.use_residual_norm and tgn_cfg.use_memory and not tgn_cfg.use_node_feats_in_gnn:
        raise ValueError(
            "`training.encoder.tgn.use_residual_norm` adds the projected node features to the output "
            "of the GNN and requires `use_node_feats_in_gnn=True` when `use_memory=True`."
        )

    for encoder in methods:
        if encoder not in ENCODERS_CFG:
            continue  # e.g. inner encoders not exposed in the config, checked in the factory
        unused = UNUSED_ENCODER_ARGS.get(encoder, [])
        missing = [
            arg
            for arg, arg_def in ENCODERS_CFG[encoder].items()
            if arg_def.type is not bool
            and arg not in unused
            and getattr(getattr(cfg.training.encoder, encoder), arg, None) is None
        ]
        if missing:
            raise ValueError(
                f"Missing arguments of the `{encoder}` encoder: "
                + ", ".join(f"training.encoder.{encoder}.{arg}" for arg in missing)
                + ". Set them in the config (default values are in default.yml) or in the CLI."
            )


def check_triage(cfg):
    """Checks that the args of the used `triage.used_method` are set."""
    method = cfg.triage.used_method
    if method is None:
        return
    method = method.strip()
    if method == "depimpact":
        evaluation = cfg.evaluation.used_method.strip()
        if evaluation not in ["node_evaluation", "node_tw_evaluation"]:
            raise ValueError(
                "Triage `depimpact` requires `evaluation.used_method` to be `node_evaluation` "
                f"or `node_tw_evaluation`, found `{evaluation}`."
            )
        method_cfg, required = cfg.triage.depimpact, ["used_method", "score_method", "workers"]
    elif method == "ocrapt_subgraph":
        if cfg.evaluation.used_method.strip() != "node_evaluation":
            raise ValueError(
                "Triage `ocrapt_subgraph` requires `evaluation.used_method=node_evaluation`."
            )
        method_cfg = cfg.triage.ocrapt
        required = ["num_hops", "top_k", "min_nodes", "max_edges", "abnormality_level"]
    else:
        raise ValueError(f"Invalid `triage.used_method={method}`.")

    missing = [arg for arg in required if getattr(method_cfg, arg, None) is None]
    if missing:
        prefix = "depimpact" if method == "depimpact" else "ocrapt"
        raise ValueError(
            f"Missing arguments of the `{method}` triage: "
            + ", ".join(f"triage.{prefix}.{arg}" for arg in missing)
            + ". Set them in the config or in the CLI."
        )


# Args of each decoder, read when the decoder is used by an objective
DECODER_REQUIRED_ARGS = {
    "edge_mlp": ["architecture_str", "src_dst_projection_coef"],
    "node_mlp": ["architecture_str"],
    "magic_gat": ["num_layers", "num_heads", "negative_slope"],
}
# Args of each objective, read when the objective is used
OBJECTIVE_REQUIRED_ARGS = {
    "reconstruct_node_features": ["loss"],
    "reconstruct_node_embeddings": ["loss"],
    "reconstruct_edge_embeddings": ["loss"],
    "reconstruct_masked_features": ["loss", "mask_rate"],
    "predict_masked_struct": ["loss"],
    "one_class": ["beta", "eps"],
}


def check_objectives(cfg):
    """Checks that the objectives in `training.decoder.used_methods` and their decoders are set."""
    decoder_cfg = cfg.training.decoder
    if decoder_cfg.used_methods is None:
        raise ValueError("Missing `training.decoder.used_methods`.")

    for objective in [o.strip() for o in decoder_cfg.used_methods.split(",")]:
        objective_cfg = getattr(decoder_cfg, objective, None)
        if objective_cfg is None or not isinstance(objective_cfg, dict):
            raise ValueError(f"Invalid objective `{objective}` in `training.decoder.used_methods`.")

        decoder = objective_cfg.get("decoder")
        if decoder is None:
            raise ValueError(
                f"Missing `training.decoder.{objective}.decoder`. Set it in the config "
                "(default values are in default.yml) or in the CLI."
            )
        decoder = decoder.strip()
        if objective == "reconstruct_masked_features" and decoder != "magic_gat":
            raise ValueError(
                "Objective `reconstruct_masked_features` only supports the `magic_gat` decoder."
            )
        if decoder == "magic_gat" and objective != "reconstruct_masked_features":
            raise ValueError(
                "Decoder `magic_gat` is a graph decoder only supported by objective "
                f"`reconstruct_masked_features`, found objective `{objective}`."
            )
        if decoder == "inner_product" and objective != "predict_edge_contrastive":
            raise ValueError(
                "Decoder `inner_product` is only supported by objective `predict_edge_contrastive`."
            )

        required = [f"{decoder}.{arg}" for arg in DECODER_REQUIRED_ARGS.get(decoder, [])]
        required += OBJECTIVE_REQUIRED_ARGS.get(objective, [])
        missing = []
        for arg in required:
            ptr = objective_cfg
            for attr in arg.split("."):
                ptr = ptr.get(attr) if isinstance(ptr, dict) else None
            if ptr is None:
                missing.append(arg)
        if missing:
            raise ValueError(
                f"Missing arguments of the `{objective}` objective: "
                + ", ".join(f"training.decoder.{objective}.{arg}" for arg in missing)
                + ". Set them in the config (default values are in default.yml) or in the CLI."
            )


# Args read by each evaluation method, that should be set in the config
EVALUATION_REQUIRED_ARGS = {
    "node_evaluation": ["threshold_method"],
    "tw_evaluation": ["threshold_method"],
    "node_tw_evaluation": ["threshold_method"],
    "queue_evaluation": ["used_method", "queue_threshold"],
    "edge_evaluation": ["threshold_method", "malicious_edge_selection"],
    "host_two_stage_evaluation": ["alpha", "beta"],
}


def check_evaluation(cfg):
    """Checks that the args of the used `evaluation.used_method` are set."""
    method = cfg.evaluation.used_method
    if method is None:
        raise ValueError("Missing `evaluation.used_method`.")
    method = method.strip()
    if method not in EVALUATION_REQUIRED_ARGS:
        raise ValueError(
            f"Invalid `evaluation.used_method={method}`. "
            f"Expected values: {list(EVALUATION_REQUIRED_ARGS.keys())}"
        )

    method_cfg = getattr(cfg.evaluation, method)
    required = list(EVALUATION_REQUIRED_ARGS[method])
    if getattr(method_cfg, "use_kmeans", None):
        required.append("kmeans_top_K")

    missing = [arg for arg in required if getattr(method_cfg, arg, None) is None]
    if missing:
        raise ValueError(
            f"Missing arguments of the `{method}` evaluation: "
            + ", ".join(f"evaluation.{method}.{arg}" for arg in missing)
            + ". Set them in the config (default values are in default.yml) or in the CLI."
        )

    # Some threshold methods rely on scores only computed by node-level objectives
    is_node_level = cfg._is_node_level and not cfg._is_hybrid_loss
    threshold_method = (getattr(method_cfg, "threshold_method", None) or "").strip()
    if threshold_method == "magic" and not (method == "node_evaluation" and is_node_level):
        raise ValueError(
            "Threshold method `magic` is only supported by `node_evaluation` with node-level objectives."
        )
    # With node-level objectives, the inference computes these scores based on `node_evaluation`
    node_threshold_method = (cfg.evaluation.node_evaluation.threshold_method or "").strip()
    if is_node_level and node_threshold_method in ["threatrace", "flash"]:
        if "predict_node_type" not in cfg.training.decoder.used_methods:
            raise ValueError(
                f"Threshold method `{node_threshold_method}` requires the `predict_node_type` objective."
            )
    if is_node_level and node_threshold_method == "threatrace":
        ratio = cfg.training.threatrace.ratio_threshold
        if ratio is None or ratio < 1.0:
            raise ValueError(
                "Threshold method `threatrace` requires `training.threatrace.ratio_threshold` >= 1 "
                f"(got {ratio})."
            )

    if method == "queue_evaluation" and cfg._is_node_level and not cfg._is_hybrid_loss:
        raise ValueError(
            "Queue evaluation requires edge-level losses. It cannot be used with node-level objectives."
        )


def check_cleaning(cfg):
    """Checks that the args of the used `construction.cleaning` methods are set."""
    methods = get_cleaning_methods_from_cfg(cfg)
    if not methods:
        return
    invalid = [m for m in methods if m not in CLEANING_METHODS]
    if invalid:
        raise ValueError(
            f"Invalid `construction.cleaning.used_methods`: {invalid}. "
            f"Use `none` or a comma-separated list among {CLEANING_METHODS}."
        )
    if cfg.construction.used_method.strip() not in ("default", "magic"):
        raise ValueError("`construction.cleaning` is only supported by the default construction.")
    for method in methods:
        method_args = getattr(cfg.construction.cleaning, method, None) or {}
        missing = [k for k, v in method_args.items() if v is None]
        if missing:
            raise ValueError(
                f"Missing arguments of the `{method}` cleaning: "
                + ", ".join(f"construction.cleaning.{method}.{k}" for k in missing)
                + ". Set them in the config (default values are in default.yml) or in the CLI."
            )
    if "remove_noisy_netflows" in methods:
        categories = [
            c.strip()
            for c in str(cfg.construction.cleaning.remove_noisy_netflows.ip_categories).split(",")
            if c.strip()
        ]
        if not categories:
            raise ValueError(
                "`construction.cleaning.remove_noisy_netflows.ip_categories` is empty."
            )
    if "dedup_window_edges" in methods and cfg.construction.fuse_edge is False:
        print(
            "Note: `dedup_window_edges` keeps one event per (source, destination, type) in each "
            "time window, which removes most of the events kept by `fuse_edge=False`."
        )


def check_tokenization(cfg):
    """Checks that `featurization.tokenization` can be used by the featurization method."""
    method = cfg.featurization.used_method.strip()
    tokenization = cfg.featurization.tokenization.used_method
    if tokenization is None:
        raise ValueError(
            "Missing `featurization.tokenization.used_method`. Set it to `none` if the "
            "featurization method does not tokenize node labels."
        )
    tokenization = tokenization.strip()

    def check_missing_args():
        # e.g. a tokenization set from the CLI in a config that does not include default.yml
        tokenization_args = getattr(cfg.featurization.tokenization, tokenization)
        missing = [k for k, v in tokenization_args.items() if v is None]
        if missing:
            raise ValueError(
                f"Missing arguments of the `{tokenization}` tokenization: "
                + ", ".join(f"featurization.tokenization.{tokenization}.{k}" for k in missing)
                + ". Set them in the config (default values are in default.yml) or in the CLI."
            )
        substitutions = tokenization_args.get("substitutions")
        if substitutions is not None:
            names = [n.strip() for n in str(substitutions).split(",") if n.strip()]
            invalid = [n for n in names if n not in SUBSTITUTION_METHODS + ["none"]]
            if invalid or not names or ("none" in names and len(names) > 1):
                raise ValueError(
                    f"Invalid `featurization.tokenization.{tokenization}.substitutions={substitutions}`: "
                    f"use `none` or a comma-separated list among {SUBSTITUTION_METHODS}."
                )

    if method == "pretrained":
        model_type = cfg.featurization.pretrained.model_type
        expected = PRETRAINED_TOKENIZATIONS.get(model_type, PRETRAINED_DEFAULT_TOKENIZATION)
        if tokenization != expected:
            raise ValueError(
                f"Pretrained model `{model_type}` uses the `{expected}` tokenization, "
                f"found `featurization.tokenization.used_method={tokenization}`."
            )
        check_missing_args()
        return

    allowed = FEATURIZATION_TOKENIZATIONS.get(method)
    if allowed is None or tokenization in allowed:
        check_missing_args()
        return
    if allowed == ["none"]:
        # The method does not read labels as text: the tokenization has no effect.
        print(
            f"Note: featurization method `{method}` does not tokenize node labels, "
            f"`featurization.tokenization.used_method={tokenization}` is ignored."
        )
        return
    raise ValueError(
        f"Featurization method `{method}` requires a tokenization among {allowed}, "
        f"found `featurization.tokenization.used_method={tokenization}`."
    )


def set_subtasks_to_restart(yml_file: str, cfg):
    """
    Given a cfg, returns a boolean for each subtask, being `True` if
    the subtask requires to be restarted and `False` if the current arguments
    do not require a restart.
    In practice, we restart a subtask if there is no TASK_FINISHED_FILE in its `_task_path`.
    """
    user_config = load_yml_file_recursive(yml_file)
    tasks_in_yml_file = set([task for task in user_config if not task.startswith("_")])

    # A task absent from the yml file can still be configured from the CLI (e.g. `--triage.used_method`)
    tasks_set_from_cli = set(getattr(cfg, "_tasks_set_from_cli", None) or [])

    should_restart = OrderedDict()
    for task in TASK_ARGS:
        if task in tasks_in_yml_file or task in tasks_set_from_cli:
            task_cfg = getattr(cfg, task)
            existing_files = [files for _, _, files in os.walk(task_cfg._task_path)]
            has_finished = any(
                [files for files in existing_files for f in files if f.endswith(TASK_FINISHED_FILE)]
            )
            should_restart[task] = not has_finished
        else:
            should_restart[task] = False

    should_restart_with_deps = get_subtasks_to_restart_with_dependencies(
        should_restart, TASK_DEPENDENCIES, cfg._force_restart
    )

    # Dicts are not accepted in the cfg
    should_restart = [(subtask, restart) for subtask, restart in should_restart.items()]
    should_restart_with_deps = [
        (subtask, restart) for subtask, restart in should_restart_with_deps.items()
    ]

    cfg._subtasks_should_restart = should_restart
    cfg._subtasks_should_restart_with_deps = should_restart_with_deps


def update_task_paths_to_restart(cfg, subtask_concat_value=None):
    """Simply recomputes if tasks should be restarted."""
    yml_file = get_yml_file(cfg._model)
    set_dataset_cfg(cfg, cfg.dataset.name)
    set_shortcut_variables(cfg)
    set_immutable_cfg(cfg)
    set_task_paths(cfg, subtask_concat_value=subtask_concat_value)
    set_subtasks_to_restart(yml_file, cfg)
    should_restart = {
        subtask: restart for subtask, restart in cfg._subtasks_should_restart_with_deps
    }
    check_edge_cases(cfg)
    return should_restart


def update_cfg_for_multi_dataset(cfg, dataset):
    cfg = deepcopy(cfg)
    cfg.dataset.name = dataset
    #     cfg.construction.multi_dataset = "none"
    should_restart = update_task_paths_to_restart(cfg)
    return cfg, should_restart


def get_dependencies(sub: str, dependencies: dict, result_set: set):
    """
    Returns the set of the subtasks happening after `sub`.
    """

    def helper(sub):
        for subtask, deps in dependencies.items():
            if sub in deps:
                result_set.add(subtask)
                helper(subtask)

    helper(sub)
    return result_set


def get_dependees(sub: str, dependencies: dict, result_set: set):
    """
    Returns the set of the subtasks happening before `sub`.
    """
    dependencies = OrderedDict(sorted(dependencies.items(), reverse=True))

    def helper(sub):
        for subtask, deps in dependencies.items():
            if sub == subtask:
                if len(deps) > 0:
                    dep = deps[0]
                    result_set.add(dep)
                    helper(dep)

    helper(sub)
    return result_set


def get_subtasks_to_restart_with_dependencies(
    should_restart: dict, dependencies: dict, force_restart: str
):
    subtasks_to_restart = set([subtask for subtask, restart in should_restart.items() if restart])

    # The last task requires to be a dependency too
    last_subtask = next(reversed(dependencies))
    dependencies["_end"] = last_subtask

    deps_set = set()
    for sub_to_restart in subtasks_to_restart:
        deps_set = get_dependencies(sub_to_restart, dependencies, deps_set)

    should_restart_with_deps = subtasks_to_restart | deps_set
    if "_end" in should_restart_with_deps:
        should_restart_with_deps.remove("_end")

    # Adds the subtasks to force restart
    # NOTE: 'viz' is a special keyword handled in main.py, strip it here to avoid ValueError
    if len(force_restart) > 0:
        for subtask in force_restart.split(","):
            subtask = subtask.strip()
            if not subtask or subtask == "viz":
                continue
            if subtask not in TASK_ARGS:
                raise ValueError(
                    f"Invalid subtask name `{subtask}` given to `--force_restart`. "
                    f"Valid tasks: {list(TASK_ARGS.keys())} + 'viz'"
                )
            force_restart_deps = get_dependencies(subtask, dependencies, set())
            if "_end" in force_restart_deps:
                force_restart_deps.remove("_end")
            force_restart_deps.add(subtask)
            should_restart_with_deps = should_restart_with_deps | force_restart_deps

    should_restart_with_deps = {task: (task in should_restart_with_deps) for task in TASK_ARGS}

    return should_restart_with_deps


def flatten_arg_values(cfg):
    def helper(dict_or_val, flatten_list):
        if isinstance(dict_or_val, dict):
            for key, value in dict_or_val.items():
                if isinstance(value, dict):
                    helper(value, flatten_list)
                else:
                    helper(f"{key}={value}", flatten_list)
        else:
            flatten_list.append(dict_or_val)

    flatten_list = []
    helper(cfg, flatten_list)
    return flatten_list


def add_cfg_args_to_parser(cfg, parser):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        elif v == "None":
            return None
        if v.lower() in ("true"):
            return True
        elif v.lower() in ("false"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    def nested_dict_to_separator_dict(nested_dict, separator="."):
        def _create_separator_dict(x, key="", separator_dict={}, keys_to_ignore=[]):
            if isinstance(x, dict):
                for k, v in x.items():
                    kk = f"{key}{separator}{k}" if key else k
                    _create_separator_dict(x[k], kk, keys_to_ignore=keys_to_ignore)
            else:
                if not any([ignore in key for ignore in keys_to_ignore]):
                    separator_dict[key] = x
            return separator_dict

        return _create_separator_dict(deepcopy(nested_dict))

    separator_dict = nested_dict_to_separator_dict(cfg)

    for k, v in separator_dict.items():
        assert isinstance(v, Arg), f"Arguments should have type `Arg`, seen {type(v)} instead."
        v = v.type
        is_bool = v == type(True)
        dtype = str2bool if is_bool else v
        parser.add_argument(f"--{k}", type=dtype)

    return parser


def get_node_feats_from_cfg(cfg):
    """{node type: [attributes used in labels]} for the node types of the dataset's schema.

    Node types are in id order. `["auto"]` means the type-specific default label.
    """
    features = cfg.construction.node_label_features
    result = {}
    for key in get_schema(cfg).node_type_names:
        raw = (getattr(features, key, None) or "auto").strip()
        result[key] = ["auto"] if raw == "auto" else [x.strip() for x in raw.split(",")]
    return result


TASK_FINISHED_FILE = "done.txt"
VIZ_MANIFEST_FILE = "viz_manifest.json"


def write_viz_manifest(task_path: str):
    """Write a viz_manifest.json alongside done.txt in evaluation task paths.

    Records exact file paths so the visualizer never needs to glob or guess
    file extensions (.pkl vs .pth).  Only fires for evaluation directories.
    """
    import json as _json

    pr_dir = os.path.join(task_path, "precision_recall_dir")
    if not os.path.isdir(pr_dir):
        return  # Not an evaluation task — nothing to do

    epochs = []
    for fname in sorted(os.listdir(pr_dir)):
        if fname.startswith("stats_model_epoch_") and not fname.endswith(".png"):
            epoch_str = fname.replace("stats_model_epoch_", "").rsplit(".", 1)[0]
            stats_path = os.path.join(pr_dir, fname)
            ext = os.path.splitext(fname)[1]  # .pth or .pkl — captured, not guessed

            scores_path = os.path.join(pr_dir, f"scores_model_epoch_{epoch_str}.pkl")
            result_path = os.path.join(pr_dir, f"result_model_epoch_{epoch_str}{ext}")
            import torch
            adp = 0.0
            disc_score = 0.0
            try:
                d = torch.load(stats_path, map_location="cpu", weights_only=False)
                adp = float(d.get("adp_score", 0.0))
                disc_score = float(d.get("discrimination", 0.0))
            except Exception:
                pass

            entry = {
                "epoch": epoch_str,
                "stats_path": stats_path,
                "scores_path": scores_path if os.path.exists(scores_path) else None,
                "result_path": result_path if os.path.exists(result_path) else None,
                "adp": adp,
                "disc_score": disc_score
            }
            epochs.append(entry)

    # Resolve training dir (sibling hash structure)
    # evaluation task_path looks like: <artifacts>/evaluation/evaluation/<hash>/<dataset>
    # training counterpart:            <artifacts>/training/training/<hash>/<dataset>
    dataset = os.path.basename(task_path)
    artifacts_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(task_path))))
    training_base = os.path.join(artifacts_root, "training", "training")

    edge_losses_dir = None
    trained_models_dir = None
    if os.path.isdir(training_base):
        # Find the training hash whose done.txt was written closest in time
        # to OUR evaluation done.txt — this ensures we get the correct
        # architecture's weights even when multiple models run back-to-back.
        eval_done = os.path.join(task_path, TASK_FINISHED_FILE)
        eval_mtime = os.path.getmtime(eval_done) if os.path.exists(eval_done) else None

        candidates = []
        for h in os.listdir(training_base):
            ds_dir = os.path.join(training_base, h, dataset)
            train_done = os.path.join(ds_dir, TASK_FINISHED_FILE)
            if os.path.isdir(ds_dir) and os.path.exists(train_done):
                t_mtime = os.path.getmtime(train_done)
                # Training must have finished BEFORE evaluation
                if eval_mtime is not None and t_mtime <= eval_mtime:
                    time_diff = eval_mtime - t_mtime
                    candidates.append((time_diff, h, ds_dir))
                else:
                    # Fallback: just use directory mtime
                    candidates.append((float('inf'), h, ds_dir))
        if candidates:
            candidates.sort()  # Smallest time_diff first = closest match
            best_train_dir = candidates[0][2]
            el = os.path.join(best_train_dir, "edge_losses")
            if os.path.isdir(el):
                edge_losses_dir = el
            tm = os.path.join(best_train_dir, "trained_models")
            if os.path.isdir(tm):
                trained_models_dir = tm

    batching_base = os.path.join(artifacts_root, "batching", "batching")
    preprocessed_graphs_dir = None
    if os.path.isdir(batching_base):
        candidates = []
        for h in os.listdir(batching_base):
            ds_dir = os.path.join(batching_base, h, dataset)
            if os.path.isdir(ds_dir):
                candidates.append((os.path.getmtime(ds_dir), h, ds_dir))
        if candidates:
            candidates.sort(reverse=True)
            best_batching_dir = candidates[0][2]
            pg = os.path.join(best_batching_dir, "preprocessed_graphs")
            if os.path.isdir(pg):
                preprocessed_graphs_dir = pg

    manifest = {
        "eval_task_path": task_path,
        "dataset": dataset,
        "edge_losses_dir": edge_losses_dir,
        "trained_models_dir": trained_models_dir,
        "preprocessed_graphs_dir": preprocessed_graphs_dir,
        "epochs": epochs,
    }

    manifest_path = os.path.join(task_path, VIZ_MANIFEST_FILE)
    with open(manifest_path, "w") as f:
        _json.dump(manifest, f, indent=2)


def set_task_to_done(task_path: str):
    with open(os.path.join(task_path, TASK_FINISHED_FILE), "w") as f:
        f.write("Task done")

    # If this is an evaluation directory, write the viz manifest
    write_viz_manifest(task_path)


def get_dates_from_cfg(cfg):
    if cfg._test_mode:
        # Get the day number of the first day in each set
        dates = [
            dates[0]
            for dates in [cfg.dataset.train_dates, cfg.dataset.val_dates, cfg.dataset.test_dates]
        ]
    else:
        dates = cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates

    return dates


def get_uncertainty_methods_to_run(cfg):
    yml_file = get_yml_file(os.path.join(UNCERTAINTY_EXP_YML_FOLDER, cfg._experiment))
    validate_yml_file(yml_file, TASK_ARGS)
    with open(yml_file, "r") as file:
        uncertainty_cfg = yaml.safe_load(file)
    methods = list(uncertainty_cfg["experiment"]["uncertainty"].keys())
    return methods


def decoder_matches_objective(decoder: str, objective: str):
    return not (
        (decoder in DECODERS_EDGE_LEVEL and objective in OBJECTIVES_NODE_LEVEL)
        or (decoder in DECODERS_NODE_LEVEL and objective in OBJECTIVES_EDGE_LEVEL)
    )
