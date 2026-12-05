import os
import time
from collections import defaultdict
from datetime import datetime
from time import mktime

import igraph as ig
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytz
import torch
import wandb
from sklearn.cluster import KMeans
from sklearn.metrics import (
    average_precision_score as ap_score,
)
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

import pidsmaker.utils.labelling as labelling
from pidsmaker.utils import console
from pidsmaker.utils.dataset_utils import (
    get_node_to_path_and_type,
    get_uuid_to_index_id,
)
from pidsmaker.utils.loss_files import read_losses, strip_loss_ext
from pidsmaker.utils.utils import (
    get_all_graphs_for_dates,
    listdir_sorted,
    log,
    mean,
    percentile_90,
)

# Assign different colors for each attack type
# Source: Tailwind 4 colors (800 shade)
attack_colors = {
    0: "black",
    1: "red",
    2: "blue",
    3: "#006045",
    4: "#005f78",
    5: "#193cb8",
    6: "#5d0ec0",
    7: "#8a0194",
    8: "#a3004c",
    9: "#1d293d"
}

def compute_topk_metrics(y_test, scores, k_values=(10, 50, 100)):
    """Compute AP@K, Precision@K, and Recall@K for given K values.

    These metrics evaluate ranking quality within the top-K predictions,
    which is more operationally meaningful than full AP in settings with
    noisy labels or extreme class imbalance.
    """
    y_test = np.array(y_test)
    scores = np.array(scores)
    sorted_idx = np.argsort(-scores)
    total_pos = y_test.sum()

    stats = {}
    for k in k_values:
        if k > len(y_test):
            continue
        top_k_labels = y_test[sorted_idx[:k]]
        n_pos_in_k = top_k_labels.sum()

        # Precision@K
        prec_k = float(n_pos_in_k / k)
        stats[f"precision@{k}"] = round(prec_k, 5)

        # Recall@K
        recall_k = float(n_pos_in_k / total_pos) if total_pos > 0 else 0.0
        stats[f"recall@{k}"] = round(recall_k, 5)

        # AP@K: average of precision values at each relevant position in top-K
        if n_pos_in_k == 0:
            ap_k = 0.0
        else:
            cumsum = np.cumsum(top_k_labels)
            precisions = cumsum / np.arange(1, k + 1)
            ap_k = float((precisions * top_k_labels).sum() / min(total_pos, k))
        stats[f"ap@{k}"] = round(ap_k, 5)

    return stats


def classifier_evaluation(y_test, y_test_pred, scores):
    # Arrays make the metrics much faster on large test sets than lists
    y_test = np.asarray(y_test).astype(np.int64, copy=False)
    y_test_pred = np.asarray(y_test_pred).astype(np.int64, copy=False)
    scores = np.asarray(scores, dtype=np.float64)
    labels_exist = y_test.sum() > 0
    binary = labels_exist and bool(np.isin(y_test, (0, 1)).all() and np.isin(y_test_pred, (0, 1)).all())
    if binary and (y_test == 0).any():
        # Same as confusion_matrix(y_test, y_test_pred).ravel() for 0/1 labels with both classes
        tp = int(np.count_nonzero((y_test == 1) & (y_test_pred == 1)))
        fp = int(np.count_nonzero((y_test == 0) & (y_test_pred == 1)))
        fn = int(np.count_nonzero((y_test == 1) & (y_test_pred == 0)))
        tn = len(y_test) - tp - fp - fn
    elif labels_exist:
        # `labels` keeps the matrix 2x2 when a single class is present (e.g. all predicted malicious)
        tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0, 1]).ravel()
    else:
        log("WARNING: Computing confusion matrix failed.")
        tn, fp, fn, tp = 1, 1, 1, 1  # only to not break tests

    eps = 1e-12
    fpr = fp / (fp + tn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    fscore = 2 * (precision * recall) / (precision + recall + eps)

    try:
        auc_val = roc_auc_score(y_test, scores)
    except ValueError as e:
        log(f"WARNING: AUC calculation failed: {e}")
        auc_val = float("nan")
    try:
        ap = ap_score(y_test, scores)
    except ValueError as e:
        log(f"WARNING: AP calculation failed: {e}")
        ap = float("nan")
    try:
        if binary and (y_test == 0).any():
            # Same as balanced_accuracy_score: mean recall of the two classes
            balanced_acc = float(np.mean([tn / (tn + fp), tp / (tp + fn)]))
        else:
            balanced_acc = balanced_accuracy_score(y_test, y_test_pred)
    except ValueError as e:
        log(f"WARNING: Balanced ACC calculation failed: {e}")
        balanced_acc = float("nan")

    sensitivity = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    lr_plus = sensitivity / (1 - specificity + eps)
    dor = (tp * tn) / (fp * fn + eps)
    mcc = compute_mcc(tp, fp, tn, fn)

    topk_stats = compute_topk_metrics(y_test, scores, k_values=(10, 50, 100))

    stats = {
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "fpr": round(fpr, 7),
        "fscore": round(fscore, 5),
        "ap": round(ap, 5),
        "accuracy": round(accuracy, 5),
        "balanced_acc": round(balanced_acc, 5),
        "auc": round(auc_val, 5),
        "lr(+)": round(lr_plus, 5),
        "dor": round(dor, 5),
        "mcc": round(mcc, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        **topk_stats,
    }
    return stats


def compute_mcc(tp, fp, tn, fn):
    numerator = (tp * tn) - (fp * fn)
    denominator = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5

    if denominator == 0:
        return 0

    mcc = numerator / denominator
    return mcc


def get_threshold(val_tw_path, threshold_method: str, alpha=1.0, contamination=0.05):
    threshold_method = threshold_method.strip()
    if threshold_method == "max_val_loss":
        return calculate_threshold(val_tw_path, threshold_method, alpha)["max"]
    elif threshold_method == "mean_val_loss":
        return calculate_threshold(val_tw_path, threshold_method)["mean"]
    elif threshold_method == "percentile":
        return calculate_threshold(val_tw_path, threshold_method, alpha)["max"]
    elif threshold_method == "threatrace":
        # The ratio threshold is already applied in the score (see `threatrace_anomaly_score`)
        return 0.0
    elif threshold_method == "flash":
        return 0.53
    elif threshold_method == "nodlink":
        return calculate_threshold(val_tw_path, threshold_method)["percentile_90"]
    elif threshold_method == "magic":
        return calculate_threshold(val_tw_path, threshold_method)["mean"]
    elif threshold_method == "ocrapt":
        # Contamination percentile: flag the top-`contamination` fraction of node scores.
        losses = []
        for file in listdir_sorted(val_tw_path):
            losses.extend(read_losses(os.path.join(val_tw_path, file), usecols=["loss"])["loss"].tolist())
        return float(np.percentile(losses, 100 * (1 - contamination)))
    elif threshold_method == "fixed_zero":
        return 0.0  # BCE decision boundary: logit > 0 <=> P(attack) > 0.5
    raise ValueError(f"Invalid threshold method `{threshold_method}`")


def get_threshold_per_type(val_tw_path, cfg, min_contamination=0.001, max_contamination=0.05):
    # per node type: contamination = own val malicious fraction, clamped to [min, max]
    node_to_type = {nid: info["type"] for nid, info in get_node_to_path_and_type(cfg).items()}
    gt_nids, _, _ = labelling.get_ground_truth(cfg)
    gt_nids = set(int(n) for n in gt_nids)

    losses_by_type = defaultdict(list)
    malicious_by_type = defaultdict(int)
    total_by_type = defaultdict(int)
    for file in listdir_sorted(val_tw_path):
        df = read_losses(os.path.join(val_tw_path, file), usecols=["node", "loss"])
        for node, loss in zip(df["node"], df["loss"]):
            nt = node_to_type.get(int(node))
            if nt is None:
                continue
            losses_by_type[nt].append(loss)
            total_by_type[nt] += 1
            if int(node) in gt_nids:
                malicious_by_type[nt] += 1

    thresholds = {}
    for nt, losses in losses_by_type.items():
        frac = malicious_by_type[nt] / total_by_type[nt] if total_by_type[nt] > 0 else 0.0
        contamination = min(max(frac, min_contamination), max_contamination)
        thresholds[nt] = float(np.percentile(losses, 100 * (1 - contamination)))
    return thresholds


def reduce_losses_to_score(losses: list[float], threshold_method: str):
    threshold_method = threshold_method.strip()
    if threshold_method == "mean_val_loss":
        return np.mean(losses)
    elif threshold_method == "percentile":
        return np.percentile(losses, 95)
    elif (
        threshold_method == "max_val_loss"
        or threshold_method == "threatrace"
        or threshold_method == "flash"
        or threshold_method == "nodlink"
        or threshold_method == "ocrapt"
        or threshold_method == "fixed_zero"
    ):
        return np.max(losses)
    raise ValueError(f"Invalid threshold method {threshold_method}")


def calculate_threshold(val_tw_dir, threshold_method, alpha=1.0):
    filelist = listdir_sorted(val_tw_dir)
    col = "magic_score" if threshold_method == "magic" else "loss"

    loss_list = []
    for file in filelist:
        f = os.path.join(val_tw_dir, file)
        loss_list.extend(read_losses(f, usecols=[col])[col].tolist())

    thr = {
        "max": max(loss_list) * alpha,
        "mean": mean(loss_list) * alpha,
        "percentile_90": percentile_90(loss_list) * alpha,
    }
    return thr


def plot_precision_recall(scores, y_truth, out_file):
    precision, recall, thresholds = precision_recall_curve(y_truth, scores)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, marker=".", label="Precision-Recall curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(True)
    precision_ticks = [i / 20 for i in range(7)]  # Generates [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    plt.yticks(precision_ticks)

    plt.savefig(out_file)


def plot_simple_scores(scores, y_truth, out_file):
    scores_0 = [score for score, label in zip(scores, y_truth) if label == 0]
    scores_1 = [score for score, label in zip(scores, y_truth) if label == 1]

    # Positions on the y-axis for the scatter plot (can be zero or any other constant)
    y_zeros = [0] * len(scores_0)  # All zeros at y=0
    y_ones = [1] * len(scores_1)  # All ones at y=1, you can also keep them at y=0 if you prefer

    plt.figure(figsize=(6, 2))  # Width, height in inches
    plt.scatter(scores_0, y_zeros, color="green")
    plt.scatter(scores_1, y_ones, color="red")

    plt.xlabel("Node anomaly scores")
    plt.yticks([0, 1], ["Benign", "Malicious"])
    plt.ylim(-0.1, 1.1)  # Adjust if necessary to bring them even closer

    plt.tight_layout()  # Ensures everything fits within the figure area
    plt.savefig(out_file)


def plot_score_seen(scores, y_truth, out_file):
    scores_0 = [score for score, label in zip(scores, y_truth) if label == 0]
    scores_1 = [score for score, label in zip(scores, y_truth) if label == 1]

    # Positions on the y-axis for the scatter plot (can be zero or any other constant)
    y_zeros = [0] * len(scores_0)  # All zeros at y=0
    y_ones = [1] * len(scores_1)  # All ones at y=1, you can also keep them at y=0 if you prefer

    plt.figure(figsize=(6, 2))  # Width, height in inches
    plt.scatter(scores_0, y_zeros, color="green")
    plt.scatter(scores_1, y_ones, color="red")

    plt.xlabel("Node anomaly scores")
    plt.yticks([0, 1], ["Seen", "Unseen"])
    plt.ylim(-0.1, 1.1)  # Adjust if necessary to bring them even closer

    plt.tight_layout()  # Ensures everything fits within the figure area
    plt.savefig(out_file)


def plot_scores_with_paths_node_level(
    scores,
    y_truth,
    nodes,
    max_val_loss_tw,
    tw_to_malicious_nodes,
    node2attacks,
    out_file,
    cfg,
    threshold=None,
):
    node_to_path = get_node_to_path_and_type(cfg)
    paths, types = [], []
    # Prints the path if it exists, else tries to print the cmd line
    for n in nodes:
        types.append(node_to_path[n]["type"])
        path = node_to_path[n]["path"]
        if path == "None":
            paths.append(node_to_path[n]["cmd"] if "cmd" in node_to_path[n] else path)
        else:
            paths.append(path)

    # Convert data to numpy arrays for easy manipulation
    scores = np.array(scores)
    y_truth = np.array(y_truth)
    types = np.array(types)
    nodes = np.array(nodes)

    # Define marker styles for each type
    marker_styles = {
        "subject": "s",  # Square
        "file": "o",  # Circle
        "netflow": "D",  # Diamond
    }
    # Node types of other datasets (e.g. hosts of network datasets)
    for t in sorted(set(types) - set(marker_styles)):
        marker_styles[t] = "^"

    # Separate the scores based on labels
    scores_0 = scores[y_truth == 0]
    scores_1 = scores[y_truth == 1]
    types_0 = types[y_truth == 0]
    types_1 = types[y_truth == 1]
    paths_0 = [path for path, label in zip(paths, y_truth) if label == 0]
    paths_1 = [path for path, label in zip(paths, y_truth) if label == 1]

    plt.figure(figsize=(12, 6))

    node2attack = np.array([list(node2attacks.get(node))[0] for node in nodes[y_truth == 1]])

    # Plot each type with a different marker for Label 0
    for t in marker_styles.keys():
        plt.scatter(
            scores_0[types_0 == t],
            [0] * sum(types_0 == t),
            marker=marker_styles[t],
            color="green",
            label=t,
        )

    # Plot each type with a different marker for Label 1
    for t in marker_styles.keys():
        mask = types_1 == t
        if not mask.any():
            continue
        plt.scatter(
            scores_1[mask],
            [1] * sum(mask),
            marker=marker_styles[t],
            color=[attack_colors.get(c, "red") for c in node2attack[mask]],
        )

    # Adding labels and title
    plt.xlabel("Scores")
    plt.ylabel("Labels")
    plt.yticks([0, 1], ["0", "1"])  # Set y-ticks to show label categories
    plt.title("Scatter Plot of Scores by Label")
    plt.legend()

    # Add vertical line at threshold if provided
    if threshold is not None:
        plt.axvline(x=threshold, color="purple", linestyle="--", label="Threshold")
        plt.legend()

    # Combine scores and paths for easy handling
    combined_scores = list(zip(scores, paths, y_truth, max_val_loss_tw, nodes))

    # Sort combined list by scores in descending order
    combined_scores_sorted = sorted(combined_scores, key=lambda x: x[0], reverse=True)

    # Separate the top scores by their labels
    keep_only = 14
    top_0 = [item for item in combined_scores_sorted if item[2] == 0][:keep_only]
    top_1 = [item for item in combined_scores_sorted if item[2] == 1][:keep_only]

    x_axis = max(scores) + max(scores) * 0.05
    # Annotate the top scores for label 0
    for i, (score, path, _, max_tw_idx, node) in enumerate(top_0):
        y_position = 0 - (i * 0.1)  # Adjust y-position for each label to avoid overlap
        plt.text(
            x_axis,
            y_position,
            f"{str(path)[:30]} ({score:.2f}): TW {max_tw_idx}, Node: {node}",
            fontsize=8,
            va="center",
            ha="left",
            color="green",
        )

    # Annotate the top scores for label 1
    for i, (score, path, _, max_tw_idx, node) in enumerate(top_1):
        y_position = 1.4 - (
            i * 0.1
        )  # Adjust y-position for each label to avoid overlap and add space between groups
        plt.text(
            x_axis,
            y_position,
            f"{str(path)[:30]} ({score:.2f}): TW {max_tw_idx}, Node: {node}",
            fontsize=8,
            va="center",
            ha="left",
            color="red",
        )

    plt.text(
        min(scores),
        1.6,
        f"Dataset: {cfg.dataset.name}",
        fontsize=8,
        va="center",
        ha="left",
        color="black",
    )
    plt.text(
        min(scores),
        1.5,
        f"Malicious TW: {str(list(tw_to_malicious_nodes.keys()))}",
        fontsize=8,
        va="center",
        ha="left",
        color="black",
    )

    finite_scores = np.array(scores)[np.isfinite(scores)]
    if len(finite_scores) == 0:
        finite_scores = np.array([0.0, 1.0])
    plt.xlim([np.min(finite_scores), max(np.max(finite_scores) * 1.5, 1e-6)])  # Adjust xlim to make space for text
    plt.ylim([-1, 2])  # Adjust ylim to ensure the text is within the figure bounds
    plt.savefig(out_file)
    plt.close()


def plot_scores_with_paths_edge_level(
    scores, y_truth, edges, tw_to_malicious_nodes, node2attacks, out_file, cfg, threshold=None
):
    node_to_path = get_node_to_path_and_type(cfg)
    paths, types = [], []
    # Prints the path if it exists, else tries to print the cmd line
    for src, dst, *_ in edges:
        src = int(src)
        dst = int(dst)
        src_type = node_to_path[src]["type"]
        dst_type = node_to_path[dst]["type"]
        types.append(src_type)

        path_src = (
            (node_to_path[src]["path"] + (", " + node_to_path[src]["cmd"]) if node_to_path[src]["cmd"] else "")
            if src_type == "subject"
            else node_to_path[src]["path"]
        )
        path_dst = (
            (node_to_path[dst]["path"] + (", " + node_to_path[dst]["cmd"]) if node_to_path[dst]["cmd"] else "")
            if dst_type == "subject"
            else node_to_path[dst]["path"]
        )
        paths.append((path_src, path_dst))

    # Convert data to numpy arrays for easy manipulation
    scores = np.array(scores)
    y_truth = np.array(y_truth)
    types = np.array(types)

    # Define marker styles for each type
    marker_styles = {
        "subject": "s",  # Square
        "file": "o",  # Circle
        "netflow": "D",  # Diamond
    }
    # Node types of other datasets (e.g. hosts of network datasets)
    for t in sorted(set(types) - set(marker_styles)):
        marker_styles[t] = "^"

    # Separate the scores based on labels
    scores_0 = scores[y_truth == 0]
    scores_1 = scores[y_truth == 1]
    types_0 = types[y_truth == 0]
    types_1 = types[y_truth == 1]

    plt.figure(figsize=(14, 6))

    malicious_elements = [n for y_true, n in zip(y_truth, edges) if y_true == 1]
    node2attack = np.array([list(node2attacks.get(node))[0] for node in malicious_elements])

    # Plot each type with a different marker for Label 0
    for t in marker_styles.keys():
        plt.scatter(
            scores_0[types_0 == t],
            [0] * sum(types_0 == t),
            marker=marker_styles[t],
            color="green",
            label=t,
        )

    # Plot each type with a different marker for Label 1
    for t in marker_styles.keys():
        mask = types_1 == t
        if not mask.any():
            continue
        plt.scatter(
            scores_1[mask],
            [1] * sum(mask),
            marker=marker_styles[t],
            color=[attack_colors.get(c, "red") for c in node2attack[mask]],
        )

    # Adding labels and title
    plt.xlabel("Scores")
    plt.ylabel("Labels")
    plt.yticks([0, 1], ["0", "1"])  # Set y-ticks to show label categories
    plt.title("Scatter Plot of Scores by Label")
    plt.legend()

    # Add vertical line at threshold if provided
    if threshold is not None:
        plt.axvline(x=threshold, color="purple", linestyle="--", label="Threshold")
        plt.legend()

    # Combine scores and paths for easy handling
    combined_scores = list(zip(scores, paths, y_truth, edges))

    # Sort combined list by scores in descending order
    combined_scores_sorted = sorted(combined_scores, key=lambda x: x[0], reverse=True)

    # Separate the top scores by their labels
    keep_only = 14
    top_0 = [item for item in combined_scores_sorted if item[2] == 0][:keep_only]
    top_1 = [item for item in combined_scores_sorted if item[2] == 1][:keep_only]

    x_axis = max(scores) + max(scores) * 0.02
    # Annotate the top scores for label 0
    for i, (score, path, _, (src, dst, _, edge_type)) in enumerate(top_0):
        y_position = 0 - (i * 0.1)  # Adjust y-position for each label to avoid overlap
        edge_type = edge_type.replace("EVENT_", "")
        plt.text(
            x_axis,
            y_position,
            f"({src}, {dst} | {node_to_path[int(src)]['type']}, {edge_type}, {node_to_path[int(dst)]['type']}): {str(path[0])[:28]} => {str(path[1])[:28]} ({score:.2f})",
            fontsize=6,
            va="center",
            ha="left",
            color="green",
        )

    # Annotate the top scores for label 1
    for i, (score, path, _, (src, dst, _, edge_type)) in enumerate(top_1):
        y_position = 1.4 - (
            i * 0.1
        )  # Adjust y-position for each label to avoid overlap and add space between groups
        edge_type = edge_type.replace("EVENT_", "")
        plt.text(
            x_axis,
            y_position,
            f"({src}, {dst} | {node_to_path[int(src)]['type']}, {edge_type}, {node_to_path[int(dst)]['type']}): {str(path[0])[:28]} => {str(path[1])[:28]} ({score:.2f})",
            fontsize=6,
            va="center",
            ha="left",
            color="red",
        )
    plt.text(
        min(scores),
        1.6,
        f"Dataset: {cfg.dataset.name}",
        fontsize=8,
        va="center",
        ha="left",
        color="black",
    )
    plt.text(
        min(scores),
        1.5,
        f"Malicious TW: {str(list(tw_to_malicious_nodes.keys()))}",
        fontsize=8,
        va="center",
        ha="left",
        color="black",
    )

    finite_scores = np.array(scores)[np.isfinite(scores)]
    if len(finite_scores) == 0:
        finite_scores = np.array([0.0, 1.0])
    plt.xlim([np.min(finite_scores), max(np.max(finite_scores) * 1.5, 1e-6)])  # Adjust xlim to make space for text
    plt.ylim([-1, 2])  # Adjust ylim to ensure the text is within the figure bounds
    plt.savefig(out_file)


def plot_scores_neat(scores, y_truth, nodes, node2attacks, out_file, threshold=None):
    # Separate scores based on labels
    scores_0 = [
        score
        for i, (score, label) in enumerate(zip(scores, y_truth))
        if label == 0 and (score > 0.9 or (score <= 0.9 and i % 500 == 1))
    ]
    scores_1 = [(score, node) for score, label, node in zip(scores, y_truth, nodes) if label == 1]

    center_coef = 0.2  # to center the lines/dots

    # Positions on the y-axis for the scatter plot
    y_zeros = [center_coef] * len(scores_0)  # All zeros at y=0
    y_ones = [1 - center_coef] * len(scores_1)  # All ones at y=1

    plt.figure(figsize=(6, 1.5))  # Width, height in inches
    plt.scatter(scores_0, y_zeros, color="green", label="Benign", rasterized=True)

    # Plot each malicious node with its corresponding color based on its attack type
    labels, colors, scores = [], [], []
    for score, node in scores_1:
        scores.append(score)
        attack_type = list(node2attacks.get(node))[0]
        labels.append(f"Attack {attack_type}")
        colors.append(attack_colors.get(attack_type, "black"))
    plt.scatter(scores, y_ones, color=colors, label=labels, rasterized=True)

    if threshold is not None:
        plt.axvline(
            x=threshold, color="black", linestyle="-", linewidth=2, label=f"Threshold: {threshold}"
        )

    plt.xlabel("Node anomaly scores")
    plt.yticks([center_coef, 1 - center_coef], ["Benign", "Malicious"])
    plt.ylim(-0.1, 1.1)  # Adjust if necessary to bring them even closer

    plt.tight_layout()  # Ensures everything fits within the figure area
    plt.savefig(out_file, dpi=300)
    plt.close()


def plot_false_positives(y_true, y_pred, out_file):
    plt.figure(figsize=(10, 6))

    plt.plot(y_pred, label="y_pred", color="blue")

    # Adding green dots for true positives (y_true == 1)
    label_indices = [i for i, true in enumerate(y_true) if true == 1]
    plt.scatter(
        label_indices, [y_pred[i] for i in label_indices], color="green", label="True Positive"
    )

    # Adding red dots for false positives (y_true == 0 and y_pred == 1)
    false_positive_indices = [
        i for i, (true, pred) in enumerate(zip(y_true, y_pred)) if true == 0 and pred == 1
    ]
    plt.scatter(
        false_positive_indices,
        [y_pred[i] for i in false_positive_indices],
        color="red",
        label="False Positive",
    )

    plt.xlabel("Index")
    plt.ylabel("Prediction Value")
    plt.title("True Positives and False Positives in Predictions")
    plt.legend()
    plt.savefig(out_file)


def plot_dor_recall_curve(scores, y_truth, out_file):
    scores = np.array(scores)
    y_truth = np.array(y_truth)
    thresholds = np.linspace(scores.min(), scores.max(), 300)

    sensitivity_list = []
    dor_list = []

    # Iterate over each threshold to calculate recall and DOR
    for threshold in thresholds:
        # Make predictions based on the threshold
        predictions = (scores >= threshold).astype(int)

        # Calculate TP, FP, TN, FN
        TN, FP, FN, TP = confusion_matrix(y_truth, predictions, labels=[0, 1]).ravel()
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0

        # Calculate Diagnostic Odds Ratio (DOR)
        if (FP * FN) == 0:
            dor = np.nan
        else:
            dor = (TP * TN) / (FP * FN)

        sensitivity_list.append(recall)
        dor_list.append(dor)

    # Convert lists to numpy arrays for plotting
    sensitivity_list = np.array(sensitivity_list)
    dor_list = np.array(dor_list)

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(sensitivity_list, dor_list, label="DOR vs Sensitivity", color="blue", marker="o")
    plt.xlabel("Sensitivity")
    plt.ylabel("Diagnostic Odds Ratio (DOR)")
    plt.title("Diagnostic Odds Ratio vs Sensitivity at Different Thresholds")
    plt.grid(True)
    plt.legend()
    plt.savefig(out_file)


def attack_hits(nodes, node2attacks):
    """(positions, attacks) of the items of `nodes` (nodes, or edge tuples) that belong to attacks:
    `attacks[j]` is `node2attacks[nodes[positions[j]]]`.

    `nodes` may be a lazy sequence with an `attack_hits(node2attacks)` method (e.g. the test
    edges of the edge evaluation), which avoids building millions of Python items."""
    if hasattr(nodes, "attack_hits"):
        return nodes.attack_hits(node2attacks)
    positions, attacks = [], []
    for i, node in enumerate(nodes):
        found = node2attacks.get(node)
        if found is not None:
            positions.append(i)
            attacks.append(found)
    return np.array(positions, dtype=np.int64), attacks


def attack_ids(nodes, node2attacks, n):
    """Attack of each item of `nodes` (the lowest when it is in several), -1 when in none."""
    ids = np.full(n, -1, dtype=np.int64)
    positions, attacks = attack_hits(nodes, node2attacks)
    for i, atts in zip(positions.tolist(), attacks):
        ids[i] = min(atts)
    return ids


def save_score_distribution(out_file, scores, y_truth, nodes, node2attacks, threshold, unit):
    """Writes the SVG of the distribution of the scores (see plot.score_distribution_svg). Never
    fails the evaluation."""
    from pidsmaker.detection.evaluation_methods.plot import write_score_distribution_svg
    from pidsmaker.utils.utils import log

    try:
        ids = attack_ids(nodes, node2attacks, len(scores))
        write_score_distribution_svg(out_file, scores, y_truth, ids, threshold=threshold, unit=unit)
    except Exception as e:  # noqa: BLE001
        log(f"Warning: could not plot the score distribution: {e!r}")


def take_items(nodes, idx):
    """Items of `nodes` at the positions `idx` (`nodes.take(idx)` for lazy sequences)."""
    if hasattr(nodes, "take"):
        return nodes.take(idx)
    return [nodes[i] for i in np.asarray(idx, dtype=np.int64).tolist()]


def _descending_order(scores):
    # Same ranking (and order of ties) as `np.argsort(scores)[::-1]` on the original values
    return np.argsort(np.asarray(scores))[::-1]


def detected_attacks_vs_precision(scores, nodes, node2attacks, labels):
    """Curve of the percentage of detected attacks vs precision, when ranking the nodes by
    descending score: (unique precisions, max percentage of detected attacks at each one).

    Duplicate precisions keep the max percentage. The curve starts at (0, 0).
    """
    labels = np.asarray(labels)
    order = _descending_order(scores)
    total_attacks = len(set(attack for attacks in node2attacks.values() for attack in attacks))
    if len(order) and total_attacks == 0:
        raise ZeroDivisionError("No attack to detect")

    sorted_labels = labels[order] == 1
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(~sorted_labels)
    precisions = tp / (tp + fp)

    # Rank at which each attack is first detected (by one of its nodes labelled malicious)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    first_rank = {}
    hit_pos, hit_attacks = attack_hits(nodes, node2attacks)
    for i, attacks in zip(hit_pos.tolist(), hit_attacks):
        if labels[i] == 1:
            for attack in attacks:
                first_rank[attack] = min(first_rank.get(attack, len(order)), int(rank[i]))
    detected = np.searchsorted(np.sort(list(first_rank.values())), np.arange(len(order)), side="right")
    percentages = (detected / max(total_attacks, 1)) * 100

    x = np.concatenate(([0.0], precisions))
    y = np.concatenate(([0.0], percentages))
    by_x = np.argsort(x, kind="stable")
    x, y = x[by_x], y[by_x]
    starts = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    return x[starts], np.maximum.reduceat(y, starts)


def plot_detected_attacks_vs_precision(scores, nodes, node2attacks, labels, out_file):
    """
    Plot the percentage of detected attacks vs precision using anomaly scores, node IDs,
    ground truth labels, and mapping of nodes to their respective attack numbers.

    Precision is on the x-axis and the cumulative percentage of detected attacks on the y-axis
    (see `detected_attacks_vs_precision`). Returns the area under the curve (ADP score); the
    figure is not saved when `out_file` is None.
    """
    unique_precisions, max_detected_attacks_percentages = detected_attacks_vs_precision(
        scores, nodes, node2attacks, labels
    )

    # Calculate area under the curve for % detected attacks vs precision
    area_under_curve = np.trapezoid(max_detected_attacks_percentages, unique_precisions) / 100
    if out_file is None:
        return area_under_curve

    # Plotting
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(
            unique_precisions,
            max_detected_attacks_percentages,
            color="b",
            label=f"Area under curve = {area_under_curve:.2f}",
        )
        plt.fill_between(
            unique_precisions, max_detected_attacks_percentages, color="blue", alpha=0.2
        )
        plt.xlabel("Precision")
        plt.ylabel("% of Detected Attacks")
        plt.title("Percentage of Detected Attacks vs Precision")
        plt.legend(loc="lower left")
        plt.xlim(0, 1)
        plt.ylim(0, 100.5)
        plt.grid(True)
        plt.savefig(out_file)
        plt.close()
    except:
        print("Error while generating ADP plot")
    return area_under_curve


def plot_recall_vs_precision(scores, nodes, node2attacks, labels, out_file):
    """
    Plot the recall vs precision using anomaly scores, node IDs, ground truth labels,
    and a mapping of node IDs to their respective attack numbers.

    This function calculates precision on the x-axis and recall on the y-axis, handles duplicate
    x-values by taking the maximum y-value for each unique x-value, and then plots it with a
    filled area under the curve.
    Ensures that the plot starts at (0, 0).
    """
    # Sort nodes by descending anomaly scores
    sorted_indices = np.argsort(scores)[::-1]
    sorted_nodes = [nodes[i] for i in sorted_indices]
    sorted_labels = [labels[i] for i in sorted_indices]

    # Initialize variables for tracking true positives and recall
    total_positives = np.sum(labels)  # Total number of actual positives
    tp = 0  # True positives
    fp = 0  # False positives

    recalls = [0]  # Start at y=0
    precisions = [0]  # Start at x=0

    # Count true positives and calculate precision and recall at each threshold
    for i, node in enumerate(sorted_nodes):
        # Update tp and fp based on the current label
        if sorted_labels[i] == 1:
            tp += 1
        else:
            fp += 1

        # Calculate precision and recall
        precision = tp / (tp + fp)
        recall = tp / total_positives

        precisions.append(precision)
        recalls.append(recall)

    # Use max recall for each unique precision
    precision_to_recall = defaultdict(list)
    for precision, recall in zip(precisions, recalls):
        precision_to_recall[precision].append(recall)

    unique_precisions = []
    max_recalls = []
    for precision, recall_list in sorted(precision_to_recall.items()):
        unique_precisions.append(precision)
        max_recalls.append(np.max(recall_list))

    # Calculate area under the curve for recall vs precision
    area_under_curve = np.trapezoid(max_recalls, unique_precisions) / 100

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(
        unique_precisions,
        max_recalls,
        color="b",
        label=f"Area under curve = {area_under_curve:.2f}",
    )
    plt.fill_between(unique_precisions, max_recalls, color="blue", alpha=0.2)
    plt.xlabel("Precision")
    plt.ylabel("Recall")
    plt.title("Recall vs Precision")
    plt.legend(loc="lower left")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.savefig(out_file)
    return area_under_curve


def plot_discrimination_metric(scores, y_truth, out_file):
    scores = np.array(scores)
    y_truth = np.array(y_truth)
    anomalous_scores = scores[y_truth == 1]
    benign_scores = scores[y_truth == 0]

    # Define the top K value
    K = len(anomalous_scores)
    if K == 0:
        return 0.0

    # Get top K scores for anomalies and benign samples
    top_anomalous_scores = np.sort(anomalous_scores)[-K:][::-1]
    top_benign_scores = np.sort(benign_scores)[-K:][::-1]

    # Calculate the boolean mask where anomalies > benign
    mask = top_anomalous_scores > top_benign_scores

    # Compute the raw separation area
    if mask.sum() > 0:
        # Positive overlap exists
        raw_area = np.trapezoid(top_anomalous_scores[mask] - top_benign_scores[mask], dx=1)
    else:
        # No positive overlap; compute negative area
        raw_area = -np.trapezoid(top_benign_scores - top_anomalous_scores, dx=1)

    # Calculate the range of scores (y-axis normalization)
    max_score = max(top_anomalous_scores.max(), top_benign_scores.max())
    min_score = min(top_anomalous_scores.min(), top_benign_scores.min())
    score_range = max_score - min_score

    # Normalize the area
    total_plot_area = score_range * K
    area = raw_area / total_plot_area

    # Visualization
    plt.figure(figsize=(8, 6))
    plt.plot(range(K), top_anomalous_scores, label="Top Anomalies", color="red")
    plt.plot(range(K), top_benign_scores, label="Top Benign", color="blue")

    # Highlight the positive or negative area
    if mask.sum() > 0:
        # Positive overlap exists
        plt.fill_between(
            range(K),
            top_anomalous_scores,
            top_benign_scores,
            where=(top_anomalous_scores > top_benign_scores),
            interpolate=True,
            color="purple",
            alpha=0.2,
            label=f"Positive Area {area:.2f}",
        )
    else:
        # No positive overlap; negative area
        plt.fill_between(
            range(K),
            top_anomalous_scores,
            top_benign_scores,
            where=(top_anomalous_scores < top_benign_scores),
            interpolate=True,
            color="orange",
            alpha=0.2,
            label=f"Negative Area {area:.2f}",
        )

    plt.xlabel("Rank")
    plt.ylabel("Anomaly Score")
    plt.title("Top K Anomalous vs Benign Scores")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.savefig(out_file)
    plt.close()
    return area


def _top_benign_mean(normalized, y_truth, k):
    """Mean of the `k` highest normalized scores of benign items."""
    benign = normalized[y_truth == 0]
    if len(benign) > k:
        benign = np.partition(benign, len(benign) - k)[-k:]
    return np.mean(np.sort(benign)[-k:][::-1])


def _normalized_scores(pred_scores):
    pred_scores = np.array(pred_scores).astype(float)
    pred_scores /= pred_scores.max() + 1e-6
    return pred_scores


def compute_discrimination_score(pred_scores, nodes, node2attacks, y_truth, k=10):
    pred_scores = _normalized_scores(pred_scores)
    y_truth = np.asarray(y_truth)

    attack2max_score = defaultdict(float)
    hit_pos, hit_attacks = attack_hits(nodes, node2attacks)
    for i, attacks in zip(hit_pos.tolist(), hit_attacks):
        for attack in attacks:
            attack2max_score[attack] = max(attack2max_score[attack], pred_scores[i])
    attack2max_score = dict(sorted(attack2max_score.items(), key=lambda item: item[0]))

    mean = _top_benign_mean(pred_scores, y_truth, k)
    att2score = {}

    for att in set.union(*list(node2attacks.values())):
        att2score[f"discrim_score_att_{att}"] = 0

    for k, v in attack2max_score.items():
        score = v - mean
        att2score[f"discrim_score_att_{k}"] = score
    att2score["discrimination"] = np.mean(list(att2score.values()))

    return att2score


def compute_discrimination_tp(pred_scores, nodes, node2attacks, y_truth, k=10):
    pred_scores = _normalized_scores(pred_scores)
    y_truth = np.asarray(y_truth)

    mean = _top_benign_mean(pred_scores, y_truth, k)
    att2tp = defaultdict(int)

    for att in set.union(*list(node2attacks.values())):
        att2tp[f"discrim_tp_att_{att}"] = 0

    hit_pos, hit_attacks = attack_hits(nodes, node2attacks)
    for i, attacks in zip(hit_pos.tolist(), hit_attacks):
        if pred_scores[i] > mean:
            for attack in attacks:
                att2tp[f"discrim_tp_att_{attack}"] += 1
    att2tp["discrim_tp_att_sum"] = np.sum(list(att2tp.values()))

    return att2tp


def compute_tp_per_attack_thr(pred_scores, nodes, node2attacks, y_truth, thr):
    pred_scores = np.array(pred_scores).astype(float)
    y_truth = np.array(y_truth)

    pred_scores /= pred_scores.max() + 1e-6
    att2tp = defaultdict(int)

    for att in set.union(*list(node2attacks.values())):
        att2tp[f"tp_att_{att}"] = 0

    for node, score in zip(nodes, pred_scores):
        if node in node2attacks:
            for attack in node2attacks[node]:
                if score > thr:
                    att2tp[f"tp_att_{attack}"] += 1

    return att2tp


def get_detected_tps(scores, src_dst_t_type, edge2attack, y_truth, cfg):
    """
    Maps each attack to edges that are true positives based on scores.

    Args:
        scores (np.ndarray or list): Confidence scores for each edge.
        src_dst_t_type (list of tuples): List of (src, dst, t, type) tuples representing edges.
        edge2attack (dict): Dictionary mapping edge indices to attack identifiers.
        y_truth (np.ndarray or list): Ground truth labels (1 for true, 0 for false).

    Returns:
        dict: Dictionary mapping attack identifiers to lists of detected true positive edges (as tuples).
    """
    # Ranking by descending score; the top k edges are true positives ranked above the first FP
    indices = _descending_order(scores)
    sorted_labels = np.asarray(y_truth)[indices]
    false_positives = np.flatnonzero(sorted_labels == 0)
    k = int(false_positives[0]) if len(false_positives) else len(indices)
    true_positive_edges = take_items(src_dst_t_type, indices[:k])

    node_to_path = get_node_to_path_and_type(cfg)

    get_label = (
        lambda data: f"{data.get('path')}-{data.get('cmd')}".replace("None-", "")
        if data["type"] == "subject"
        else data.get("path")
    )

    # Map true positive edges to their attacks
    attack_to_detected_edges = {}
    attacks = set.union(*list(edge2attack.values()))
    for att in attacks:
        attack_to_detected_edges[att] = []
    for edge in true_positive_edges:
        attack = list(edge2attack.get(edge))[0]
        if attack is not None:  # Only include edges with a valid attack mapping
            src_node = node_to_path[int(edge[0])]
            dst_node = node_to_path[int(edge[1])]
            edge = (
                get_label(src_node),
                get_label(dst_node),
                src_node["type"],
                dst_node["type"],
            ) + edge
            attack_to_detected_edges[attack].append(edge)

    return attack_to_detected_edges


def get_detected_tps_node_level(scores, nodes, node2attack, y_truth, cfg):
    """
    Maps each attack to nodes that are true positives based on scores.

    Args:
        scores (np.ndarray or list): Confidence scores for each node.
        nodes (list of tuples): List of nodes.
        node2attack (dict): Dictionary mapping node indices to attack identifiers.
        y_truth (np.ndarray or list): Ground truth labels (1 for true, 0 for false).

    Returns:
        dict: Dictionary mapping attack identifiers to lists of detected true positive nodes (as tuples).
    """
    # Ensure inputs are numpy arrays for easier manipulation
    scores = np.array(scores)
    y_truth = np.array(y_truth)

    # Create an array of indices to sort by scores
    indices = np.argsort(scores)[::-1]  # Sort in descending order

    # Sort scores, edges, and labels based on descending scores
    sorted_scores = scores[indices]
    sorted_nodes = [nodes[i] for i in indices]
    sorted_labels = y_truth[indices]

    # Find the cutoff k where no false positives (label 0) are included
    k = 0
    for i, label in enumerate(sorted_labels):
        if label == 0:  # Stop at the first false positive
            k = i
            break
        k = i + 1  # Include all true positives up to this point

    # Select the top k nodes (true positives)
    true_positive_nodes = sorted_nodes[:k]
    true_positive_indices = indices[:k]

    node_to_path = get_node_to_path_and_type(cfg)

    get_label = (
        lambda data: f"{data.get('path')}-{data.get('cmd')}".replace("None-", "")
        if data["type"] == "subject"
        else data.get("path")
    )

    # Map true positive nodes to their attacks
    attack_to_detected_nodes = defaultdict(list)
    for node in true_positive_nodes:
        attack = list(node2attack.get(node))[0]
        if attack is not None:  # Only include nodes with a valid attack mapping
            node_msg = get_label(node_to_path[int(node)]) + str(node)
            attack_to_detected_nodes[attack].append(node_msg)

    return dict(attack_to_detected_nodes)


def get_ground_truth_nids(cfg):
    # ground_truth_nids, ground_truth_paths = [], {}
    # for file in cfg.dataset.ground_truth_relative_path:
    #     with open(os.path.join(cfg._ground_truth_dir, file), 'r') as f:
    #         reader = csv.reader(f)
    #         for row in reader:
    #             node_uuid, node_labels, node_id = row[0], row[1], row[2]
    #             ground_truth_nids.append(int(node_id))
    #             ground_truth_paths[int(node_id)] = node_labels
    ground_truth_nids, ground_truth_paths, uuid_to_node_id = labelling.get_ground_truth(cfg)
    return set(ground_truth_nids), ground_truth_paths


def get_ground_truth_uuid_to_node_id(cfg):
    # uuid_to_node_id = {}
    # for file in cfg.dataset.ground_truth_relative_path:
    #     with open(os.path.join(cfg._ground_truth_dir, file), 'r') as f:
    #         reader = csv.reader(f)
    #         for row in reader:
    #             node_uuid, node_labels, node_id = row[0], row[1], row[2]
    #             uuid_to_node_id[node_uuid] = node_id
    ground_truth_nids, ground_truth_paths, uuid_to_node_id = labelling.get_ground_truth(cfg)
    return uuid_to_node_id


def compute_tw_labels(cfg, losses_dir=None, tw_names=None):
    """
    Gets the malcious node IDs present in each time window.

    When losses_dir is provided, enumerates the CSV files from that directory
    instead of the raw graph files.  This is important because intra-graph
    batching may split a single graph into multiple sub-batches, each producing
    its own CSV.  Using the CSV file list ensures the TW indices here match
    those assigned in node_evaluation.

    When tw_names is provided (list of "start~end" strings, e.g. returned by
    `load_losses_per_time_window`), TW indices follow that list instead.
    """
    out_path = cfg.construction._tw_labels
    out_file = os.path.join(out_path, "tw_to_malicious_nodes.pkl")
    uuid_to_node_id = get_ground_truth_uuid_to_node_id(cfg)

    # Edge GT may reference nodes not in the node-level GT CSVs (e.g. dst
    # files in attack edges).  Build a full uuid->index_id map as fallback.
    if labelling._has_edge_csvs(cfg):
        full_uuid2nid, _ = get_uuid_to_index_id(cfg)
        for uuid, nid in full_uuid2nid.items():
            if uuid not in uuid_to_node_id:
                uuid_to_node_id[uuid] = str(nid)

    os.makedirs(out_path, exist_ok=True)

    t_to_node = labelling.get_t2malicious_node(cfg)

    # Use CSV loss files when available so TW indices match node_evaluation
    if tw_names is not None:
        test_tw_files = list(tw_names)
    elif losses_dir is not None and os.path.isdir(losses_dir):
        test_tw_files = listdir_sorted(losses_dir)
    else:
        graph_dir = cfg.transformation._graphs_dir
        test_tw_files = get_all_graphs_for_dates(graph_dir, cfg.dataset.test_dates)

    num_found_event_labels = 0
    tw_to_malicious_nodes = defaultdict(list)
    for i, tw in enumerate(test_tw_files):
        date = tw.split("/")[-1]
        start, end = (
            datetime_to_ns_time_US_handle_nano(date.split("~")[0], timezone=cfg.dataset.timezone),
            datetime_to_ns_time_US_handle_nano(date.split("~")[1], timezone=cfg.dataset.timezone),
        )

        for t, node_ids in t_to_node.items():
            if start < t < end:
                for node_id in node_ids:  # src, dst, or [src, dst] malicious nodes
                    tw_to_malicious_nodes[i].append(node_id)
                num_found_event_labels += 1

    log(f"Matched {num_found_event_labels}/{len(t_to_node)} event timestamps to test time windows.")
    torch.save(tw_to_malicious_nodes, out_file)

    # Used to retrieve node ID from node raw UUID
    # node_labels_path = os.path.join(cfg._ground_truth_dir, cfg.dataset.ground_truth_events_relative_path)

    # uuid_to_node_id = get_ground_truth_uuid_to_node_id(cfg)

    # Create a mapping TW number => malicious node IDs
    all_malicious_nodes = set()
    for tw, nodes in tw_to_malicious_nodes.items():
        unique_nodes, counts = np.unique(nodes, return_counts=True)
        node_to_count = {node: count for node, count in zip(unique_nodes, counts)}

        node_to_count = {
            uuid_to_node_id[node_id]: count for node_id, count in node_to_count.items()
        }
        all_malicious_nodes.update(node_to_count.keys())
        # pprint(node_to_count, width=1)
        tw_to_malicious_nodes[tw] = node_to_count

    log(
        f"Total distinct malicious nodes across time windows: "
        f"{len(all_malicious_nodes)} / {len(uuid_to_node_id)} ground-truth nodes"
    )

    return tw_to_malicious_nodes


def _tw_name_to_ns_range(name, timezone):
    name = strip_loss_ext(os.path.basename(name))
    start, end = name.split("~")
    return (
        datetime_to_ns_time_US_handle_nano(start, timezone=timezone),
        datetime_to_ns_time_US_handle_nano(end, timezone=timezone),
    )


def load_losses_per_time_window(losses_dir, cfg, max_unmatched_ratio=0.01):
    """Loads the loss files of a split/epoch directory and groups their rows by time window.

    The CSVs written during inference do not necessarily map 1:1 to the time
    windows (graphs) built during construction: intra-graph batching splits a
    graph into several CSVs, while global/inter-graph batching may merge several
    graphs into a single CSV. Time-window-level evaluations (tw, node_tw, queue)
    require the original windows, so edges are re-assigned to the test graph
    whose time range contains their timestamp.

    If the CSVs have no `time` column (node-level objectives) or the timestamps
    cannot be matched with the test graphs, each CSV is considered as one window.

    Returns:
        tuple: (tw_names, tw_to_df) where tw_names is the ordered list of
        "start~end" window names (indices match `compute_tw_labels(cfg, tw_names=tw_names)`)
        and tw_to_df maps a window index to the DataFrame of its rows. Windows
        without any row are absent from tw_to_df.
    """
    files = listdir_sorted(losses_dir)
    dfs = [read_losses(os.path.join(losses_dir, f)) for f in files]
    per_file_names = [strip_loss_ext(f) for f in files]
    per_file = (per_file_names, {i: df for i, df in enumerate(dfs)})

    if len(dfs) == 0 or not all("time" in df.columns for df in dfs):
        return per_file

    graph_files = get_all_graphs_for_dates(cfg.transformation._graphs_dir, cfg.dataset.test_dates)
    if len(graph_files) == 0:
        log("WARNING: no test graph found, using loss files as time windows.")
        return per_file

    tw_names = [os.path.basename(f) for f in graph_files]
    ranges = np.array([_tw_name_to_ns_range(n, cfg.dataset.timezone) for n in tw_names])
    starts, ends = ranges[:, 0], ranges[:, 1]

    df = pd.concat(dfs, ignore_index=True)
    times = df["time"].to_numpy(dtype=np.int64)
    tw_idx = np.searchsorted(starts, times, side="right") - 1
    unmatched = (tw_idx < 0) | (times > ends[np.clip(tw_idx, 0, None)])
    unmatched_ratio = unmatched.mean() if len(times) > 0 else 0.0
    if unmatched_ratio > max_unmatched_ratio:
        log(
            f"WARNING: {unmatched_ratio:.1%} of edges do not fall in any test graph time window, "
            "using loss files as time windows."
        )
        return per_file

    df["_tw"] = np.clip(tw_idx, 0, len(tw_names) - 1)
    tw_to_df = {
        int(tw): group.drop(columns="_tw").reset_index(drop=True)
        for tw, group in df.groupby("_tw", sort=True)
    }
    console.log_once(  # Same for each epoch
        f"Grouped {len(files)} loss files into {len(tw_to_df)}/{len(tw_names)} non-empty time windows."
    )
    return tw_names, tw_to_df


def datetime_to_ns_time_US_handle_nano(nano_date_str, timezone="US/Eastern"):
    date = nano_date_str.split(".")[0]
    nanos = nano_date_str.split(".")[1]

    tz = pytz.timezone(timezone)
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = str(timestamp).split(".")[0] + nanos
    return int(timeStamp)


def viz_graph(
    edge_index,
    edge_scores,
    node_scores,
    node_to_correct_pred,
    malicious_nodes,
    node_to_path_and_type,
    anomaly_threshold,
    out_dir,
    tw,
    cfg,
    n_hop,
    fuse_nodes,
):
    # On OpTC, the degree is too high so we remove 90% of non-malicious nodes
    # for visualization.
    # if dataset == "OPTC":
    #     OPTC_NODE_TO_VISUALIZE = 201  # Set the node viz manually
    #     idx = edge_index[0, :] == OPTC_NODE_TO_VISUALIZE

    #     if 1 not in y[idx]:
    #         return

    #     edge_index = edge_index[:, idx]
    #     edge_scores = edge_scores[idx]
    #     y = y[idx]

    #     indices_0 = np.where(y == 0)[0]
    #     indices_1 = np.where(y == 1)[0]

    #     selected_indices_0 = np.random.choice(
    #         indices_0, size=int(len(indices_0) * 0.1), replace=False
    #     )
    #     final_indices = np.concatenate((selected_indices_0, indices_1))
    #     np.random.shuffle(final_indices)

    #     edge_index = edge_index[:, final_indices]
    #     edge_scores = edge_scores[final_indices]
    #     y = y[final_indices]

    if edge_index.shape[0] != 2:
        edge_index = np.array([edge_index[:, 0], edge_index[:, 1]])

    if fuse_nodes:
        idx = 0
        merged_nodes = defaultdict(lambda: defaultdict(int))
        merged_edges = defaultdict(lambda: defaultdict(list))
        old_node_to_merged_node = defaultdict(list)
        for i, (src, dst, score) in enumerate(zip(edge_index[0], edge_index[1], edge_scores)):
            edge_tuple = []
            for node in [src, dst]:
                path = node_to_path_and_type[node]["path"]
                typ = node_to_path_and_type[node]["type"]

                if (path, typ) not in merged_nodes:
                    merged_nodes[(path, typ)] = {"idx": idx, "label": 0, "predicted": 0}
                    idx += 1
                edge_tuple.append(merged_nodes[(path, typ)]["idx"])
                old_node_to_merged_node[node] = merged_nodes[(path, typ)]["idx"]

                # If only one malicious node is present in the merged node, it is malicious
                merged_nodes[(path, typ)]["label"] = max(
                    merged_nodes[(path, typ)]["label"], int(node in malicious_nodes)
                )
                # I fonly one good prediction of the merged nodes is correct, we set predicted=1. If node not predicted, we set to -1
                merged_nodes[(path, typ)]["predicted"] = max(
                    merged_nodes[(path, typ)]["predicted"], int(node_to_correct_pred.get(node, -1))
                )

            merged_edges[tuple(edge_tuple)]["t"].append(i)
            merged_edges[tuple(edge_tuple)]["score"].append(score)

        new_edge_index = np.array(list(merged_edges.keys())).T
        merged_edge_scores = [np.max(d["score"]) for _, d in merged_edges.items()]
        edge_t = [f"{np.min(d['t'])}-{np.max(d['t'])}" for _, d in merged_edges.items()]

        # sorted_merged_nodes = dict(sorted(merged_nodes.items(), key=lambda item: item[1]))
        unique_nodes, unique_labels, unique_predicted, unique_paths, unique_types = (
            [],
            [],
            [],
            [],
            [],
        )
        for (path, typ), d in merged_nodes.items():
            unique_nodes.append(d["idx"])
            unique_labels.append(d["label"])
            unique_predicted.append(d["predicted"])
            unique_paths.append(path)
            unique_types.append(typ)

        source_nodes = malicious_nodes
        new_source_nodes = {old_node_to_merged_node[n] for n in source_nodes}

    else:
        # Flatten edge_index and map node IDs to a contiguous range starting from 0
        unique_nodes, new_edge_index = np.unique(edge_index.flatten(), return_inverse=True)
        new_edge_index = new_edge_index.reshape(edge_index.shape)
        unique_paths = [node_to_path_and_type[n]["path"] for n in unique_nodes]
        unique_types = [node_to_path_and_type[n]["type"] for n in unique_nodes]
        unique_labels = [n in malicious_nodes for n in unique_nodes]
        unique_predicted = [node_to_correct_pred.get(n, -1) for n in unique_nodes]
        edge_t = list(range(len(edge_index[0])))

        source_nodes = malicious_nodes
        source_node_map = {old: new for new, old in enumerate(unique_nodes)}
        new_source_nodes = [source_node_map.get(node, -1) for node in source_nodes]

    G = ig.Graph(edges=[tuple(e) for e in new_edge_index.T], directed=True)

    # Node attributes
    G.vs["original_id"] = unique_nodes
    G.vs["path"] = unique_paths
    G.vs["type"] = unique_types
    G.vs["shape"] = [
        "rectangle" if typ == "file" else "circle" if typ == "subject" else "triangle"
        for typ in unique_types
    ]

    G.vs["label"] = unique_labels
    G.vs["predicted"] = unique_predicted
    G.es["t"] = edge_t

    # Edge attributes
    G.es["anomaly_score"] = edge_scores

    # Find N-hop neighborhoods for the source nodes
    neighborhoods = set()
    for node in new_source_nodes:
        if node == -1:
            # Warning: one malicious node in {source_nodes} was not seen in the dataset ({new_source_nodes}).
            continue
        neighborhood = G.neighborhood(node, order=n_hop)
        neighborhoods.update(neighborhood)

    # Create a subgraph with only the n-hop neighborhoods
    subgraph = G.subgraph(neighborhoods)

    BENIGN = "#44BC"
    ATTACK = "#FF7E79"
    FAILURE = "red"
    SUCCESS = "green"

    visual_style = {}
    visual_style["bbox"] = (700, 700)
    visual_style["margin"] = 40
    visual_style["layout"] = subgraph.layout("kk")

    visual_style["vertex_size"] = 13
    visual_style["vertex_width"] = 13
    visual_style["vertex_label_dist"] = 1.3
    visual_style["vertex_label_size"] = 6
    visual_style["vertex_label_font"] = 1
    visual_style["vertex_color"] = [ATTACK if label else BENIGN for label in subgraph.vs["label"]]
    visual_style["vertex_label"] = subgraph.vs["path"]
    visual_style["vertex_frame_width"] = 2
    visual_style["vertex_frame_color"] = [
        "black" if predicted == -1 else SUCCESS if predicted else FAILURE
        for predicted in subgraph.vs["predicted"]
    ]

    visual_style["edge_curved"] = 0.1
    visual_style["edge_width"] = 1  # [3 if label else 1 for label in y_hat]
    visual_style["edge_color"] = (
        "gray"  # ["red" if label else "gray" for label in subgraph.es["y"]]
    )
    visual_style["edge_label"] = [
        f"s:{x:.2f}\nt:{t}" for x, t in zip(subgraph.es["anomaly_score"], subgraph.es["t"])
    ]
    visual_style["edge_label_size"] = 6
    visual_style["edge_label_color"] = "#888888"
    visual_style["edge_arrow_size"] = 8
    visual_style["edge_arrow_width"] = 8

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 12))

    # Plot the graph using igraph
    plot = ig.plot(subgraph, target=ax, **visual_style)

    # Create legend handles
    legend_handles = [
        mpatches.Patch(color=BENIGN, label="Benign"),
        mpatches.Patch(color=ATTACK, label="Attack"),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="k",
            markersize=10,
            label="Subject",
            markeredgewidth=1,
        ),
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor="k",
            markersize=10,
            label="File",
            markeredgewidth=1,
        ),
        plt.Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            markerfacecolor="k",
            markersize=10,
            label="IP",
            markeredgewidth=1,
        ),
        mpatches.Patch(edgecolor=FAILURE, label="False Pos/Neg", facecolor="none"),
        mpatches.Patch(edgecolor=SUCCESS, label="True Pos/Neg", facecolor="none"),
    ]

    # Add legend to the plot
    ax.legend(handles=legend_handles, loc="upper right", fontsize="medium")

    # Save the plot with legend
    out_file = f"{n_hop}-hop_attack_graph_tw_{tw}"
    svg = os.path.join(out_dir, f"{out_file}.png")
    plt.savefig(svg)
    plt.close(fig)

    print(f"Graph {svg} saved, with attack nodes:\t {','.join([str(n) for n in source_nodes])}.")
    return {out_file: wandb.Image(svg)}


def compute_kmeans_labels(results, topk_K):
    nodes_to_score = sorted(
        [(node_id, d["score"]) for node_id, d in results.items()], key=lambda x: x[1]
    )
    nodes_to_score = np.array(nodes_to_score, dtype=object)
    score_values = nodes_to_score[:, 1].astype(float)

    last_N_scores = score_values[-topk_K:]
    last_N_nodes = nodes_to_score[-topk_K:]

    # KMeans needs at least 2 samples: with a single node, it is the top anomaly
    if len(last_N_scores) < 2:
        for node_id in last_N_nodes[:, 0]:
            results[node_id]["y_hat"] = 1
        return results

    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
    kmeans.fit(last_N_scores.reshape(-1, 1))

    centroids = kmeans.cluster_centers_.flatten()
    highest_cluster_index = np.argmax(centroids)

    # Extract scores from the highest value cluster
    highest_value_cluster_indices = np.where(kmeans.labels_ == highest_cluster_index)[0]
    highest_value_cluster = last_N_nodes[highest_value_cluster_indices]

    # Extract scores and nodes from the highest cluster
    cluster_scores = highest_value_cluster[:, 1].astype(float)
    anomaly_nodes = highest_value_cluster[:, 0]

    for idx in highest_value_cluster_indices:
        global_idx = len(score_values) - len(last_N_scores) + idx
        node_id = nodes_to_score[global_idx, 0]
        results[node_id]["y_hat"] = 1

    return results


def transform_attack2nodes_to_node2attacks(attack2nodes):
    node2attacks = defaultdict(set)
    for attack, nodes in attack2nodes.items():
        for node in nodes:
            node2attacks[node].add(attack)
    return dict(node2attacks)


def get_metrics_if_all_attacks_detected(pred_scores, nodes, attack_to_GPs):
    """FPs and TPs ranked above the item (node or edge) that makes all the attacks detected,
    items being ranked by descending (score, item)."""
    nodes_per_attack = [v["nids"] if isinstance(v, dict) else v for k, v in attack_to_GPs.items()]
    total_attack_nodes = sum(len(nodes_set) for nodes_set in nodes_per_attack)
    scores = np.asarray(pred_scores, dtype=np.float64)

    # Attacks (indices in `nodes_per_attack`) of each item
    node2attack_ids = defaultdict(set)
    for i, nodes_set in enumerate(nodes_per_attack):
        for node in nodes_set:
            node2attack_ids[node].add(i)
    hit_pos, hit_attacks = attack_hits(nodes, dict(node2attack_ids))
    is_hit = np.zeros(len(scores), dtype=bool)
    is_hit[hit_pos] = True

    # Best score of each attack: it is detected once this score is reached
    best = {}
    for i, attacks in zip(hit_pos.tolist(), hit_attacks):
        for attack in attacks:
            best[attack] = max(best.get(attack, -np.inf), scores[i])
    if not nodes_per_attack:
        tps = fps = 0
    elif len(best) < len(nodes_per_attack):
        # Some attacks are never detected: all the items are counted
        tps = int(is_hit.sum())
        fps = len(scores) - tps
    else:
        # All the attacks are detected among the items of the lowest best score, ordered by
        # descending item
        threshold = min(best.values())
        above = scores > threshold
        tps = int((is_hit & above).sum())
        fps = int(above.sum()) - tps
        detected = {attack for attack, score in best.items() if score > threshold}
        tie = np.flatnonzero(scores == threshold)
        attacks_of = dict(zip(hit_pos.tolist(), hit_attacks))
        for _, i in sorted(zip(take_items(nodes, tie), tie.tolist()), reverse=True):
            attacks = attacks_of.get(i)
            if attacks is not None:
                detected |= attacks
            if len(detected) == len(nodes_per_attack):
                break
            if attacks is not None:
                tps += 1
            else:
                fps += 1

    precision = tps / (tps + fps + 1e-12)
    recall = tps / (total_attack_nodes + 1e-12)

    return fps, tps, precision, recall


def two_hop_relaxed_metrics(mp_mask, gp_mask, adjacency):
    def _khop(mask_bool, k):
        m = mask_bool.astype(np.float32)
        for _ in range(k):
            m = ((adjacency @ m) + m > 0).astype(np.float32)
        return m > 0

    tp_m = mp_mask & gp_mask
    fp_m = mp_mask & ~gp_mask
    fn_m = gp_mask & ~mp_mask
    two_hop_gp = _khop(gp_mask, 2)
    two_hop_tp = _khop(tp_m, 2)
    fpl = fp_m & ~two_hop_gp              # forgive FP within 2 hops of a GT node
    tpl = tp_m | (fn_m & two_hop_tp)      # credit missed GT within 2 hops of a TP
    fn = fn_m & ~two_hop_tp
    tp, fp, fn = int(tpl.sum()), int(fpl.sum()), int(fn.sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "fscore": f1, "tp": tp, "fp": fp, "fn": fn}


# Metrics of the one-line summary of each epoch, when they are computed
SUMMARY_METRICS = [
    "adp_score", "discrimination", "ap", "auc", "tp", "fp", "fn", "mcc", "precision", "recall",
]  # fmt: skip

# First metrics of the best epoch (see `log_best_epoch`), followed by the others
BEST_EPOCH_METRICS = [
    "adp_score", "ap", "auc", "mcc", "precision", "recall", "tp", "fp", "tn", "fn",
]  # fmt: skip

# Key, in the stats of an epoch, of the lines of its detailed analysis (e.g. the score of each
# malicious node), logged for the best epoch only and removed from the stats (see `pop_report`)
REPORT_KEY = "_report"


def detection_mark(detected):
    """Colored TP/FN mark of a malicious node or time window."""
    return console.style("TP", "green") if detected else console.style("FN", "red")


def pop_report(stats):
    """Removes and returns the analysis lines of `stats` (see `REPORT_KEY`)."""
    return stats.pop(REPORT_KEY, None) or []


def epoch_name(model_epoch_dir):
    """"model_epoch_13" -> "epoch 13"."""
    epoch = model_epoch_dir.rsplit("_", 1)[-1]
    return f"epoch {epoch}" if epoch.isdigit() else model_epoch_dir


def log_epoch_summary(stats):
    parts = [
        f"{console.style(k, 'dim')} {console.format_value(stats[k])}"
        for k in SUMMARY_METRICS
        if k in stats and isinstance(stats[k], (int, float))
    ]
    log("  ".join(parts))


def log_best_epoch(stats, cfg, report=(), selection=None):
    """Logs the detailed analysis (`report`, e.g. the score of each malicious node) and all the
    metrics of the best epoch, selected by `selection` (default: `evaluation.best_model_selection`)."""
    if stats is None:
        return
    selection = selection or cfg.evaluation.best_model_selection
    print(flush=True)
    log(
        console.style(f"Best epoch: {stats.get('epoch')}", "bold")
        + console.style(f"  (selection: {selection})", "dim")
    )
    for i, line in enumerate(report):
        if line.startswith(" "):
            log(line)
        elif i + 1 < len(report) and report[i + 1].startswith(" "):  # Title of a non-empty section
            log(console.style(line, "bold"))
    first = [k for k in BEST_EPOCH_METRICS if k in stats]
    others = [k for k in stats if k not in first and k != "epoch"]
    console.metrics({k: stats[k] for k in first + others})
    for name, key in [("scores", "scores_file"), ("model", "model_path")]:
        if stats.get(key):
            log(f"{console.style(name.ljust(7), 'dim')} {stats[key]}")
