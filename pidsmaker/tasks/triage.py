import os
from collections import defaultdict

import torch
import wandb

from pidsmaker.detection.evaluation_methods.evaluation_utils import classifier_evaluation
from pidsmaker.triage.tracing_methods import (
    depimpact,
    ocrapt_subgraph,
)
from pidsmaker.utils.utils import get_all_graphs_for_dates, listdir_sorted, log


def get_new_stats(tw_to_info, evaluation_results, cfg):
    method = cfg.evaluation.used_method.strip()
    if method == "node_tw_evaluation":
        flat_y_truth = []
        flat_y_hat = []
        scores = []
        for tw, nid_to_result in evaluation_results.items():
            for nid, result in nid_to_result.items():
                score, y_hat, y_true = result["score"], result["y_hat"], result["y_true"]
                scores.append(score)
                flat_y_truth.append(y_true)
                if int(tw) in tw_to_info:
                    flat_y_hat.append(int(str(nid) in tw_to_info[int(tw)]["subgraph_nodes"]))
                else:
                    flat_y_hat.append(0)

        new_stats = classifier_evaluation(flat_y_truth, flat_y_hat, scores)
    elif method == "node_evaluation":
        node_results = {}
        for tw, nid_to_result in evaluation_results.items():
            for nid, result in nid_to_result.items():
                score, y_hat, y_true = result["score"], result["y_hat"], result["y_true"]

                if nid not in node_results:
                    node_results[nid] = {}
                node_results[nid]["score"] = score
                node_results[nid]["y_true"] = y_true
                if int(tw) in tw_to_info:
                    node_results[nid]["y_hat"] = int(
                        str(nid) in tw_to_info[int(tw)]["subgraph_nodes"]
                    )
                else:
                    node_results[nid]["y_hat"] = 0

        flat_y_truth = []
        flat_y_hat = []
        scores = []

        for nid, data in node_results.items():
            flat_y_truth.append(data["y_true"])
            flat_y_hat.append(data["y_hat"])
            scores.append(data["score"])
        new_stats = classifier_evaluation(flat_y_truth, flat_y_hat, scores)

    return new_stats


def transfer_results_of_node_evaluation(results_without_tw, tw_to_timestr, cfg):
    base_dir = cfg.transformation._graphs_dir
    results = defaultdict(lambda: defaultdict(dict))

    for tw, timestr in tw_to_timestr.items():
        # Graphs are stored in one folder per day, named `graph_<YYYY-MM-DD>`
        graph_dir = os.path.join(base_dir, f"graph_{timestr[:10]}", timestr)
        graph = torch.load(graph_dir, weights_only=False)

        for node_id in graph.nodes():
            node_id = int(node_id)

            if node_id in results_without_tw:
                results[tw][node_id]["score"] = results_without_tw[node_id]["score"]
                results[tw][node_id]["y_hat"] = results_without_tw[node_id]["y_hat"]
                results[tw][node_id]["y_true"] = results_without_tw[node_id]["y_true"]

    return results


def main(cfg):
    if cfg.triage.used_method is None:
        return

    # OCR-APT subgraph triage is self-contained: it reads the detector's node_scores.pt
    if cfg.triage.used_method == "ocrapt_subgraph":
        stats = ocrapt_subgraph.main(cfg)
        log("==" * 20)
        log("OCR-APT subgraph triage (2-hop-relaxed node evaluation):")
        for k, v in stats.items():
            log(f"{k}: {v}")
        log("==" * 20)
        wandb.log({"tracing_" + k: v for k, v in stats.items()})
        return

    in_dir = cfg.evaluation._precision_recall_dir
    test_losses_dir = os.path.join(cfg.training._edge_losses_dir, "test")

    best_mcc, best_stats = -1e6, {}
    best_model_epoch = listdir_sorted(test_losses_dir)[-1]
    for model_epoch_dir in listdir_sorted(test_losses_dir):
        stats_file = os.path.join(in_dir, f"stats_{model_epoch_dir}.pth")
        stats = torch.load(stats_file, weights_only=False)
        if stats["mcc"] > best_mcc:
            best_mcc = stats["mcc"]
            best_stats = stats
            best_model_epoch = model_epoch_dir

    if cfg.featurization.used_method.strip() == "none":  # no feature files (rules)
        graphs = get_all_graphs_for_dates(cfg.transformation._graphs_dir, cfg.dataset.test_dates)
        tw_to_time = {tw: os.path.basename(path) for tw, path in enumerate(graphs)}
    else:
        sorted_tw_paths = sorted(
            os.listdir(os.path.join(cfg.feat_inference._edge_embeds_dir, "test"))
        )
        tw_to_time = {}
        for tw, tw_file in enumerate(sorted_tw_paths):
            tw_to_time[tw] = tw_file[:-20]

    method = cfg.evaluation.used_method.strip()

    results_file = os.path.join(in_dir, f"result_{best_model_epoch}.pth")
    if method == "node_tw_evaluation":
        results = torch.load(results_file, weights_only=False)
    elif method == "node_evaluation":
        results_without_tw = torch.load(results_file, weights_only=False)
        results = transfer_results_of_node_evaluation(results_without_tw, tw_to_time, cfg)

    if cfg.triage.used_method == "depimpact":
        tw_to_info, all_traced_nodes = depimpact.main(results, tw_to_time, cfg)
        new_stats = get_new_stats(tw_to_info=tw_to_info, evaluation_results=results, cfg=cfg)

        log(f"Best model epoch is {best_model_epoch}")
        log("==" * 20)
        log("Before triage:")
        for k, v in best_stats.items():
            log(f"{k}: {v}")
        log("==" * 20)

        stats_traced = {}
        log("After triage:")
        for k, v in new_stats.items():
            log(f"{k}: {v}")
            stats_traced["tracing_" + k] = v
        log("==" * 20)

        # wandb.log(best_stats)
        wandb.log(stats_traced)
