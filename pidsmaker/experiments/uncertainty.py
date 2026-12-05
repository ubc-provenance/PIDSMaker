import copy
import math
import os
import shutil

import numpy as np
import torch.nn as nn
import wandb
from torch_geometric.nn import MessagePassing

from pidsmaker.config import update_task_paths_to_restart


def update_cfg_for_uncertainty_exp(
    method: str, index: int, iterations: int, cfg, hyperparameter=None
):
    index = index + 1

    if method == "hyperparameter":
        delta = cfg.experiment.uncertainty.hyperparameter.delta
        mid_value = math.floor(iterations / 2) + 1

        # we want delta to be like [-0.4, -0.2, 0, 0.2, 0.4], for delta=0.2
        if index < mid_value:
            delta = -delta * (mid_value - index)
        elif index > mid_value:
            delta = delta * (index - mid_value)
        else:
            delta = 0

        if hyperparameter == "text_h_dim":
            clear_files_from_featurization(cfg)
            if cfg.featurization.emb_dim is not None:
                cfg.featurization.emb_dim += int(delta * cfg.featurization.emb_dim)
        else:
            clear_files_from_training(cfg)
            if hyperparameter == "lr":
                cfg.training.lr += delta * cfg.training.lr
            elif hyperparameter == "num_epochs":
                cfg.training.num_epochs += int(delta * cfg.training.num_epochs)
            elif hyperparameter == "gnn_h_dim":
                cfg.training.node_hid_dim += int(delta * cfg.training.node_hid_dim)
            else:
                raise ValueError(f"Invalid hyperparameter {hyperparameter}")

    elif method == "mc_dropout":
        clear_files_from_training(cfg)
        cfg._is_running_mc_dropout = True

    elif method == "bagged_ensemble":
        # Here, force_restart will be at the beninning so no need to rm files
        min_num_days = cfg.experiment.uncertainty.bagged_ensemble.min_num_days
        num_days = min_num_days + index - 1
        available_train_days = sorted(cfg.dataset.train_dates + cfg.dataset.unused_dates)
        cfg.dataset.train_dates = available_train_days[:num_days]

    return cfg


def prepare_for_deep_ensemble(cfg, iteration):
    """Update tasks to restart based on the deep ensemble method used"""
    method = cfg.experiment.uncertainty.deep_ensemble.method
    
    if method == "same_seed":
        subtask_concat_value = {
            "subtask": cfg.experiment.uncertainty.deep_ensemble.restart_from,
            "concat_value": str(iteration),
        }
        
    elif method == "increasing_seed":
        restart_from = cfg.experiment.uncertainty.deep_ensemble.restart_from
        cfg = copy.deepcopy(cfg)
        # Seeds may be unset (None) in some configs (e.g. featurization.seed in kairos.yml),
        # in which case we start from 0.
        # Every task from `restart_from` on gets a new seed: restarting from the featurization also
        # changes the seed of the training (otherwise, systems whose features do not depend on the
        # seed, e.g. one-hot types, would train the same model at every run).
        if restart_from == "featurization":
            cfg.featurization.seed = (cfg.featurization.seed or 0) + iteration
            cfg.training.seed = (cfg.training.seed or 0) + iteration
        elif restart_from == "training":
            cfg.training.seed = (cfg.training.seed or 0) + iteration
        else:
            raise ValueError(f"Invalid `restart_from` value")
        
        subtask_concat_value = None
        
    else:
        raise ValueError(f"Invalid deep ensemble method `{method}`")

    should_restart = update_task_paths_to_restart(
        cfg, subtask_concat_value=subtask_concat_value
    )
    return should_restart, cfg

# Utils
def clear_files_from_training(cfg):
    """Removes task paths to avoid old artifacts + consequently force restarts from training"""
    paths = [cfg.training._task_path, cfg.evaluation._task_path]

    for path in paths:
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)


def clear_files_from_featurization(cfg):
    paths = [
        cfg.featurization._task_path,
        cfg.feat_inference._task_path,
    ]

    for path in paths:
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)

    clear_files_from_training(cfg)


def include_metric_in_stats(value):
    return np.isreal(value) and not isinstance(value, wandb.Image)


def fuse_hyperparameter_metrics(method_to_metrics):
    r"""
    For each hyperparameter i \in H at iteration j, we do the mean of the metrics for all hyperparameters
    in H. Basically, we compute a single list of metrics from all lists of metrics for each hyperparam.
    """
    mean_metrics = {}
    metrics = method_to_metrics[list(method_to_metrics.keys())[0]][0].items()

    for metric, val in metrics:
        if include_metric_in_stats(val):
            all_values = []
            for param, list_of_dict in method_to_metrics.items():
                values = [d[metric] for d in list_of_dict if "precision" in d]
                all_values.append(values)
            if not any(None in l for l in all_values):
                mean_metrics[metric] = np.mean(all_values, axis=0)

    list_of_dict = [
        dict(zip(mean_metrics.keys(), values)) for values in zip(*mean_metrics.values())
    ]
    return list_of_dict


def avg_std_metrics(method_to_metrics):
    metrics = fuse_hyperparameter_metrics(method_to_metrics)

    result = {}
    metric_keys = metrics[0].keys()
    for key in metric_keys:
        values = [entry[key] for entry in metrics if key in entry]
        result[f"{key}_mean"] = np.mean(values)
        result[f"{key}_std"] = np.std(values)
        result[f"{key}_std_rel"] = np.std(values) / (np.mean(values) + 1e-12) * 100

    return result


def max_metrics(method_to_metrics, metric="adp_score"):
    metrics = method_to_metrics[list(method_to_metrics.keys())[0]]
    valid = [(i, m) for i, m in enumerate(metrics) if metric in m]
    if not valid:
        return {}
    max_idx = valid[np.argmax([m[metric] for _, m in valid])][0]

    result = {}
    metric_keys = metrics[max_idx].keys()
    for key in metric_keys:
        if key in metrics[max_idx]:
            value = metrics[max_idx][key]
            if include_metric_in_stats(value):
                result[f"{key}_max"] = value

    return result


def min_metrics(method_to_metrics, metric="adp_score"):
    metrics = method_to_metrics[list(method_to_metrics.keys())[0]]
    valid = [(i, m) for i, m in enumerate(metrics) if metric in m]
    if not valid:
        return {}
    min_idx = valid[np.argmin([m[metric] for _, m in valid])][0]

    result = {}
    metric_keys = metrics[min_idx].keys()
    for key in metric_keys:
        if key in metrics[min_idx]:
            value = metrics[min_idx][key]
            if include_metric_in_stats(value):
                result[f"{key}_min"] = value

    return result


def push_best_files_to_wandb(method_to_metrics, cfg):
    if "deep_ensemble" in method_to_metrics:
        best_run = best_metric_pick_best_run(method_to_metrics)
        for metric, value in best_run.items():
            if metric.endswith("img"):
                out_dir = "/".join(best_run["scores_file"].split("/")[:-1])
                wandb.save(best_run["scores_file"], out_dir)  # saves the scores for the best run
        wandb.log(best_run)  # logs all best metrics and images for easy analysis


def best_metric_pick_best_run(method_to_metrics):
    metrics = [e for e in method_to_metrics["deep_ensemble"] if "adp_score" in e]
    if not metrics:
        return {}
    adp_scores = np.array([e["adp_score"] for e in metrics])
    max_adp_mask = adp_scores == adp_scores.max()

    # Filter only the elements with max adp_score and get the one with the highest discrimination
    filtered_metrics = [metrics[i] for i in range(len(metrics)) if max_adp_mask[i]]
    best_run = max(filtered_metrics, key=lambda e: e.get("discrimination", float("-inf")))

    return best_run


# MC Dropout
class DropoutWrapper(nn.Module):
    def __init__(self, module: nn.Module, p):
        super().__init__()
        self.module = module
        self.dropout = nn.Dropout(p)

    def forward(self, x, *args, **kwargs):
        x = self.dropout(x)
        x = self.module(x, *args, **kwargs)
        return x


class IdentityWrapper(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


LAYERS_WITH_DROPOUT = [nn.Linear, nn.GRU, MessagePassing]


def add_dropout_to_model(model, p, layers_with_dropout=LAYERS_WITH_DROPOUT):
    """Add Dropout layers after each Linear layer, except the last one."""

    def add_dropout_to_modules(model):
        modules = list(model.named_children())

        for name, module in modules:
            if isinstance(module, nn.Dropout):  # we remove all initial dropout
                setattr(model, name, IdentityWrapper())
            elif any(
                isinstance(module, l) for l in layers_with_dropout
            ):  # and add dropout before layers
                setattr(model, name, DropoutWrapper(module, p=p))
            else:
                add_dropout_to_modules(module)
        return model

    add_dropout_to_modules(model.encoder)


def activate_dropout_inference(model):
    """Enable dropout during inference (MC Dropout), including nested modules."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
