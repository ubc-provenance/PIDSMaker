"""Model factory for building PIDS components.

This module creates encoder, decoder, and objective components based on configuration.
Supports multiple encoder architectures (SAGE, GAT, GIN, GLSTM, etc.) and objectives
(reconstruction, prediction, contrastive learning, few-shot detection).
"""
import os

import torch
import torch.nn as nn

from pidsmaker.config import (
    ENCODER_WRAPPERS,
    OBJECTIVES_NODE_LEVEL,
    OBJECTIVES_WITHOUT_DECODER,
    decoder_matches_objective,
)
from pidsmaker.decoders import *
from pidsmaker.detection.flash_detection import FlashScorer
from pidsmaker.detection.magic_knn import MagicScorer
from pidsmaker.detection.node_scoring import NodeScorer
from pidsmaker.detection.threatrace_detection import ThreaTraceScorer
from pidsmaker.encoders import *
from pidsmaker.experiments.uncertainty import add_dropout_to_model
from pidsmaker.losses import *
from pidsmaker.model import Model
from pidsmaker.objectives import *
from pidsmaker.tgn import IdentityMessage, LastAggregator, TGNMemory, TimeEncodingMemory
from pidsmaker.utils.data_utils import GraphReindexer, materialize_batch, to_original_node_ids
from pidsmaker.utils.dataset_utils import (
    get_node_map,
    get_num_edge_type,
    get_edge_attrs_dim,
    get_possible_events,
    get_rel2id,
)
from pidsmaker.hetero import get_metadata


def build_model(data_sample, device, cfg, max_node_num, all_data=None):
    """
    Builds and loads the initial model into memory.
    The `data_sample` is required to infer the shape of the layers.
    `all_data` is an optional tuple (val_data, test_data) used by the
    predict_edge_supervised objective to extract attack edge features.
    """
    msg_dim, edge_dim, in_dim = get_dimensions_from_data_sample(materialize_batch(data_sample))

    graph_reindexer = GraphReindexer(
        device=device,
        num_nodes=max_node_num,
        fix_buggy_graph_reindexer=cfg.batching.fix_buggy_graph_reindexer,
    )

    encoder = encoder_factory(
        cfg,
        msg_dim=msg_dim,
        in_dim=in_dim,
        edge_dim=edge_dim,
        device=device,
        max_node_num=max_node_num,
        graph_reindexer=graph_reindexer,
    )
    objectives = objective_factory(
        cfg, in_dim=in_dim, graph_reindexer=graph_reindexer, device=device,
        all_data=all_data, edge_dim=edge_dim,
    )
    objective_few_shot = few_shot_decoder_factory(
        cfg, device=device, graph_reindexer=graph_reindexer
    )
    model = model_factory(encoder, objectives, objective_few_shot, cfg, device=device)

    if cfg._is_running_mc_dropout:
        dropout = cfg.experiment.uncertainty.mc_dropout.dropout
        add_dropout_to_model(model, p=dropout)

    return model


def model_factory(encoder, objectives, objective_few_shot, cfg, device):
    """Create Model instance combining encoder with objectives.

    Args:
        encoder: Neural encoder module (SAGE, GAT, TGN, etc.)
        objectives: List of training objectives (reconstruction, prediction, etc.)
        objective_few_shot: Few-shot detection objective (optional)
        cfg: Configuration object
        device: PyTorch device (cuda/cpu)

    Returns:
        Model: Complete model moved to specified device
    """
    return Model(
        encoder=encoder,
        objectives=objectives,
        objective_few_shot=objective_few_shot,
        device=device,
        is_running_mc_dropout=cfg._is_running_mc_dropout,
        use_few_shot=cfg.training.decoder.use_few_shot,
        freeze_encoder=cfg.training.decoder.few_shot.freeze_encoder,
        fuse_duplicate_edges_training=cfg.training.fuse_duplicate_edges_training,
        is_hybrid_loss=cfg._is_hybrid_loss,
    ).to(device)


def encoder_block_factory(cfg, msg_dim, in_dim, edge_dim, device, max_node_num):
    node_hid_dim = cfg.training.node_hid_dim
    node_out_dim = cfg.training.node_out_dim
    dropout = cfg.training.encoder.dropout
    tgn_memory_dim = cfg.training.encoder.tgn.tgn_memory_dim
    tgn_time_dim = cfg.training.encoder.tgn.tgn_time_dim
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    use_event_type_encoding = (
        "event_type_encoding" in cfg.training.encoder.used_methods
    )

    node_map = get_node_map(cfg, from_zero=True)

    # If edge features are used, we set them here
    # edge_dim = 0
    # edge_features = list(
    #     map(lambda x: x.strip(), cfg.batching.edge_features.split(","))
    # )
    # for edge_feat in edge_features:
    #     if edge_feat in ["edge_type", "edge_type_triplet"]:
    #         edge_dim += get_num_edge_type(cfg)
    #     elif edge_feat == "msg":
    #         edge_dim += msg_dim
    #     elif edge_feat == "time_encoding":
    #         if not use_tgn:
    #             raise TypeError("Edge feature `time_encoding` is only available if TGN is used.")
    #         edge_dim += tgn_memory_dim
    #     elif edge_feat == "none":
    #         pass
    #     else:
    #         raise ValueError(f"Invalid edge feature {edge_feat}")

    if use_tgn:
        in_dim = tgn_memory_dim
    
    if use_event_type_encoding:
        edge_dim = in_dim
        
    edge_features = cfg.batching.edge_features
    if "time_encoding" in edge_features:
        edge_dim = (edge_dim or 0) + tgn_time_dim

    # `check_encoders` ensures that a single base encoder is used, with optional wrappers
    methods = [m.strip() for m in cfg.training.encoder.used_methods.replace("-", ",").split(",")]
    for method in methods:
        if method in ENCODER_WRAPPERS:
            pass

        # Basic GNN encoders
        elif method == "graph_attention":
            encoder = GraphAttentionEmbedding(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                edge_dim=edge_dim or None,
                activation=activation_fn_factory(cfg.training.encoder.graph_attention.activation),
                dropout=dropout,
                num_heads=cfg.training.encoder.graph_attention.num_heads,
                concat=cfg.training.encoder.graph_attention.concat,
                flow=cfg.training.encoder.graph_attention.flow,
                num_layers=cfg.training.encoder.graph_attention.num_layers,
                final_activation=bool(cfg.training.encoder.graph_attention.final_activation),
            )
        elif method == "hetero_graph_transformer":
            node_map = get_node_map(cfg, from_zero=True)
            metadata = get_metadata(get_possible_events(cfg), node_map)

            encoder = HeteroGraphTransformer(
                in_dim=in_dim,
                out_dim=node_out_dim,
                num_heads=cfg.training.encoder.hetero_graph_transformer.num_heads,
                num_layers=cfg.training.encoder.hetero_graph_transformer.num_layers,
                metadata=metadata,
                device=device,
                node_map=node_map,
            )
        elif method == "egraphsage":
            encoder = EGraphSAGE(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                edge_dim=edge_dim or None,
                activation=activation_fn_factory(cfg.training.encoder.egraphsage.activation),
                dropout=dropout,
                num_layers=cfg.training.encoder.egraphsage.num_layers,
                undirected=cfg.training.encoder.egraphsage.undirected is not False,
            )
        elif method == "argus":
            encoder = ArgusEncoder(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                edge_dim=edge_dim or None,
                num_layers=cfg.training.encoder.argus.num_layers,
                dropout=dropout,
            )
        elif method == "lares":
            lares_cfg = cfg.training.encoder.lares
            encoder = LaresEncoder(
                in_dim=in_dim,
                out_dim=node_out_dim,
                num_nodes=max_node_num,
                edge_dim=edge_dim or None,
                dropout=dropout,
                flow=(lares_cfg.flow or "target_to_source").strip(),
                use_node_features=bool(lares_cfg.use_node_features),
            )
        elif method == "gcn":
            encoder = GCN(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                activation=activation_fn_factory(cfg.training.encoder.gcn.activation),
                dropout=dropout,
                num_layers=cfg.training.encoder.gcn.num_layers,
            )
        elif method == "sage":
            encoder = SAGE(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                activation=activation_fn_factory(cfg.training.encoder.sage.activation),
                dropout=dropout,
                num_layers=cfg.training.encoder.sage.num_layers,
            )
        elif method == "gat":
            encoder = GAT(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                activation=activation_fn_factory(cfg.training.encoder.gat.activation),
                dropout=dropout,
                num_heads=cfg.training.encoder.gat.num_heads,
                concat=cfg.training.encoder.gat.concat,
                num_layers=cfg.training.encoder.gat.num_layers,
            )
        elif method == "gin":
            encoder = GIN(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                edge_dim=edge_dim or None,
                dropout=dropout,
                activation=activation_fn_factory(cfg.training.encoder.gin.activation),
                num_layers=cfg.training.encoder.gin.num_layers,
            )
        elif method == "sum_aggregation":
            encoder = SumAggregation(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
            )
        elif method == "rgcn":
            encoder = RGCN(
                in_dim=in_dim,
                out_dim=node_out_dim,
                num_relations=get_num_edge_type(cfg),
                num_layers=cfg.training.encoder.rgcn.num_layers,
                activation=activation_fn_factory(cfg.training.encoder.rgcn.activation),
                dropout=dropout,
            )
        elif method == "rgcn_per_type":
            act_name = cfg.training.encoder.rgcn_per_type.activation
            encoder = PerTypeRGCN(
                in_dim=in_dim,
                out_dim=node_out_dim,
                num_relations=get_num_edge_type(cfg),
                num_layers=cfg.training.encoder.rgcn_per_type.num_layers,
                activation_factory=lambda: activation_fn_factory(act_name),
                dropout=dropout,
                num_node_types=cfg.dataset.num_node_types,
            )

        # System-specific encoders
        elif method == "shadewatcher":
            sw_cfg = cfg.training.encoder.shadewatcher
            encoder = ShadeWatcherEncoder(
                in_dim=in_dim,
                emb_dim=node_hid_dim,
                out_dim=node_out_dim,
                num_edge_types=get_num_edge_type(cfg),
                hidden_dims=parse_int_list(sw_cfg.hidden_dims),
                kg_dim=sw_cfg.kg_dim,
                kg_neg_ratio=sw_cfg.kg_neg_ratio,
                kg_margin=sw_cfg.kg_margin,
                dropout=dropout,
            )
        elif method == "glstm":
            encoder = GLSTM(
                in_features=in_dim,
                out_features=node_out_dim,
                cell_clip=None,
                type_specific_decoding=False,
                exclude_file=True,
                exclude_ip=True,
                typed_hidden_rep=False,
                edge_dim=None,
                full_param=False,
                # TODO: we should use 10 here; edge type indices start from 1
                num_edge_type=max(15, get_num_edge_type(cfg) + 1),
            ).to(device)
        elif method == "rcaid_gat":
            rcaid_cfg = cfg.training.encoder.rcaid_gat
            encoder = RCaidGAT(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                dropout=dropout,
                num_layers=getattr(rcaid_cfg, "num_layers", None) or 2,
                num_heads=getattr(rcaid_cfg, "num_heads", None) or 1,
            )
        elif method == "sum_aggregation":
            encoder = SumAggregation(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
            )
        elif method == "magic_gat":
            encoder = MagicGAT(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                n_layers=cfg.training.encoder.magic_gat.num_layers,
                n_heads=cfg.training.encoder.magic_gat.num_heads,
                feat_drop=0.1,
                attn_drop=0.0,
                negative_slope=cfg.training.encoder.magic_gat.negative_slope,
                residual=True,
                activation=activation_fn_factory(cfg.training.encoder.magic_gat.activation),
                is_decoder=False,
                edge_dim=edge_dim or None,
            )

        # Sequence model over the graph2vec embeddings of the last snapshots (ProGrapher)
        elif method == "textrcnn":
            check_snapshot_batching(cfg)
            textrcnn_cfg = cfg.training.encoder.textrcnn
            encoder = TextRCNN(
                emb_dim=cfg.featurization.emb_dim,
                hid_dim=node_hid_dim,
                num_layers=textrcnn_cfg.num_layers,
                sequence_length=textrcnn_cfg.sequence_length,
                dropout=dropout,
                rnn_type=textrcnn_cfg.rnn_type.strip(),
            )

        # MLP encoders
        elif method == "none":
            encoder = LinearEncoder(in_dim, node_out_dim)
        elif method == "custom_mlp":
            encoder = CustomMLPEncoder(
                in_dim=in_dim,
                out_dim=node_out_dim,
                architecture=cfg.training.encoder.custom_mlp.architecture_str,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Invalid encoder {method}")
    
    return encoder

def inner_encoder_factory(cfg, in_dim, encoder, original_edge_dim, node_map, edge_map, max_node_num, device):
    use_ancestor_encoding = "ancestor_encoding" in cfg.training.encoder.used_methods
    use_entity_type_encoding = (
        "entity_type_encoding" in cfg.training.encoder.used_methods
    )
    use_event_type_encoding = (
        "event_type_encoding" in cfg.training.encoder.used_methods
    )
    if use_entity_type_encoding:
        encoder = EntityLinearEncoder(
            in_dim=in_dim,
            out_dim=in_dim,
            encoder=encoder,
            activation=True,
            num_node_types=cfg.dataset.num_node_types,
        )

    if use_event_type_encoding:
        encoder = EventLinearEncoder(
            in_dim=original_edge_dim,
            out_dim=in_dim,
            possible_events=get_possible_events(cfg),
            node_map=node_map,
            edge_map=edge_map,
            encoder=encoder,
            activation=True,
        )

    if use_ancestor_encoding:
        encoder = AncestorEncoder(
            in_dim=in_dim,
            out_dim=in_dim,  # try in_dim*2 ou out_dim
            edge_dim=original_edge_dim,
            encoder=encoder,
            num_nodes=max_node_num,
            device=device,
        )
        
    return encoder

def encoder_factory(cfg, msg_dim, in_dim, edge_dim, device, max_node_num, graph_reindexer):
    node_out_dim = cfg.training.node_out_dim
    dropout = cfg.training.encoder.dropout
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    node_map = get_node_map(cfg, from_zero=True)
    edge_map = get_rel2id(cfg, from_zero=True)
        
    # Learned node ID embeddings are concatenated to the input node features
    use_node_id_embedding = "node_id_embedding" in cfg.training.encoder.used_methods
    node_id_dim = cfg.training.encoder.node_id_embedding.dim if use_node_id_embedding else 0
    encoder_in_dim = in_dim + node_id_dim

    encoder = encoder_block_factory(cfg, msg_dim, encoder_in_dim, edge_dim, device, max_node_num)
    tgn_pre_encoder = None
            
    encoder = inner_encoder_factory(cfg, encoder_in_dim, encoder, edge_dim, node_map, edge_map, max_node_num, device)

    if use_node_id_embedding:
        encoder = NodeIdEmbedding(
            encoder,
            num_nodes=max_node_num,
            dim=node_id_dim,
            all_nodes=bool(cfg.training.encoder.node_id_embedding.all_nodes),
        )
    if "snapshot_gru" in cfg.training.encoder.used_methods:
        gru_cfg = cfg.training.encoder.snapshot_gru
        encoder = SnapshotGRU(
            encoder,
            num_nodes=max_node_num,
            in_dim=node_out_dim,
            out_dim=node_out_dim,
            hidden_dim=gru_cfg.hidden_dim,
            dropout=gru_cfg.dropout or 0.0,
        )
    
    tgn_cfg = cfg.training.encoder.tgn
    time_dim = tgn_cfg.tgn_time_dim
    use_node_feats_in_gnn = tgn_cfg.use_node_feats_in_gnn
    use_memory = tgn_cfg.use_memory
    use_time_order_encoding = tgn_cfg.use_time_order_encoding
    project_src_dst = tgn_cfg.project_src_dst
    tgn_memory_dim = tgn_cfg.tgn_memory_dim
    edge_features = cfg.batching.edge_features
    use_time_enc = "time_encoding" in edge_features

    tgn_in_dim = in_dim

    memory = None
    if use_tgn:
        if use_memory:
            memory = TGNMemory(
                max_node_num,
                msg_dim,
                tgn_memory_dim,
                time_dim,
                message_module=IdentityMessage(msg_dim, tgn_memory_dim, time_dim),
                aggregator_module=LastAggregator(),
                device=device,
            )
        elif use_time_enc:
            memory = TimeEncodingMemory(
                max_node_num,
                time_dim,
                device=device,
            )
    
    # Standard TGN
    if use_tgn:
        encoder = TGNEncoder(
            encoder=encoder,
            memory=memory,
            time_encoder=memory.time_enc if memory else None,
            in_dim=tgn_in_dim,
            memory_dim=tgn_memory_dim,
            out_dim=node_out_dim,
            use_node_feats_in_gnn=use_node_feats_in_gnn,
            edge_features=edge_features,
            device=device,
            use_memory=use_memory,
            use_time_enc=use_time_enc,
            edge_dim=edge_dim,
            use_time_order_encoding=use_time_order_encoding,
            project_src_dst=project_src_dst,
            is_hetero=cfg._is_hetero,
            node_map=node_map,
            edge_map=edge_map,
            tgn_pre_encoder=tgn_pre_encoder,
            dropout=dropout,
            use_residual_norm=tgn_cfg.use_residual_norm,
        )

    return encoder


def decoder_factory(
    method, objective, cfg, in_dim, out_dim, device, objective_cfg=None, edge_dim=None
):
    """Build decoder for specified objective and method.

    Args:
        method: Decoder type (edge_mlp, node_mlp, nodlink, magic_gat, none)
        objective: Objective name (for config lookup)
        cfg: Global configuration
        in_dim: Input dimension (encoder output)
        out_dim: Output dimension (target task dimension)
        device: PyTorch device
        objective_cfg: Objective-specific config (defaults to cfg.training.decoder)

    Returns:
        decoder: Decoder module or identity function
    """
    if objective_cfg is None:
        objective_cfg = cfg.training.decoder
    decoder_cfg = getattr(getattr(objective_cfg, objective), method, None)

    if method == "edge_mlp":
        return CustomEdgeMLP(
            in_dim=in_dim,
            out_dim=out_dim,
            architecture=decoder_cfg.architecture_str,
            dropout=cfg.training.encoder.dropout,
            src_dst_projection_coef=decoder_cfg.src_dst_projection_coef,
        )
    elif method == "node_mlp":
        return CustomMLPDecoder(
            in_dim=in_dim,
            out_dim=out_dim,
            architecture=decoder_cfg.architecture_str,
            dropout=cfg.training.encoder.dropout,
        )
    elif method == "nodlink":
        return NodLinkDecoder(
            in_dim=in_dim,
            out_dim=out_dim,
            device=device,
        )
    elif method == "magic_gat":
        # MAGIC's feature decoder: the concatenated encoder layers (`in_dim`) are projected to
        # `node_out_dim` (`encoder_to_decoder`), then decoded by a GAT without final activation
        return MagicGAT(
            in_dim=in_dim,
            hid_dim=cfg.training.node_hid_dim,
            out_dim=out_dim,
            n_layers=decoder_cfg.num_layers,
            n_heads=decoder_cfg.num_heads,
            feat_drop=0.1,
            attn_drop=0.0,
            negative_slope=decoder_cfg.negative_slope,
            residual=True,
            activation=activation_fn_factory(
                decoder_cfg.activation or cfg.training.encoder.magic_gat.activation
            ),
            is_decoder=True,
            edge_dim=edge_dim,
            in_proj_dim=cfg.training.node_out_dim,
        )
    elif method == "none":
        if in_dim != out_dim:
            raise ValueError(
                f"Decoder `none` of objective `{objective}` requires the input of the decoder to have "
                f"the expected output size ({out_dim}), found size {in_dim}. Use another decoder "
                f"or set the encoder's output size (e.g. `training.node_out_dim`) to {out_dim}."
            )
        return lambda x: x
    else:
        raise ValueError(f"Invalid decoder {method}")


def _load_attack_features(cfg, edge_scores_path, top_n, all_data):
    """Extract x_src and x_dst tensors for the top-N highest-loss attack edges.

    Matches edges from the edge_scores pickle (srcnode, dstnode, time) against
    the already-preprocessed val+test graph data using original node IDs.
    all_data is a tuple (val_data, test_data) where each element is a list of
    dataset lists (list[list[CollatableTemporalData]]).
    """
    import pandas as pd
    from pidsmaker.utils.utils import log

    edge_scores = torch.load(edge_scores_path, map_location="cpu", weights_only=False)
    top_attacks = edge_scores.nlargest(top_n, "loss")[["srcnode", "dstnode", "time"]]
    attack_keys = set(
        zip(top_attacks["srcnode"].tolist(),
            top_attacks["dstnode"].tolist(),
            top_attacks["time"].tolist())
    )

    atk_x_src_list, atk_x_dst_list, atk_edge_type_list = [], [], []
    found_keys = set()
    n_graphs_scanned = 0

    for split_data in all_data:          # (val_data, test_data)
        for dataset in split_data:       # list of datasets (multi-dataset)
            for g in dataset:            # individual time-window batches
                g = materialize_batch(g)
                # original_edge_index holds global IDs (before reindexing);
                # g.src/g.dst have been overwritten with local 0..N-1 indices.
                orig_ei = to_original_node_ids(g.original_edge_index).cpu()
                src_np = orig_ei[0].numpy()
                dst_np = orig_ei[1].numpy()
                t_np = g.t.cpu().numpy()
                n_graphs_scanned += 1

                for i, (s, d, t) in enumerate(zip(src_np, dst_np, t_np)):
                    key = (int(s), int(d), int(t))
                    if key in attack_keys and key not in found_keys:
                        atk_x_src_list.append(g.x_src[i].cpu())
                        atk_x_dst_list.append(g.x_dst[i].cpu())
                        atk_edge_type_list.append(g.edge_type[i].cpu())
                        found_keys.add(key)

    if not atk_x_src_list:
        # Diagnostic: show sample values from both sides to help identify the mismatch
        sample_attack = list(attack_keys)[:3]
        sample_data = []
        for split_data in all_data:
            for dataset in split_data:
                for g in dataset:
                    s0 = int(g.original_edge_index[0, 0].item())
                    d0 = int(g.original_edge_index[1, 0].item())
                    t0 = int(g.t[0].item())
                    sample_data.append((s0, d0, t0))
                    if len(sample_data) >= 3:
                        break
                if len(sample_data) >= 3:
                    break
            if len(sample_data) >= 3:
                break
        raise ValueError(
            f"predict_edge_supervised: no attack edges found after scanning {n_graphs_scanned} graph batches.\n"
            f"  Attack keys (srcnode, dstnode, time) sample: {sample_attack}\n"
            f"  Graph data (src, dst, t) sample:             {sample_data}\n"
            "Check that the edge_scores_path matches the dataset being trained on."
        )

    log(
        f"predict_edge_supervised: loaded {len(atk_x_src_list)}/{len(attack_keys)} "
        f"attack edge features from '{edge_scores_path}'"
    )
    return torch.stack(atk_x_src_list), torch.stack(atk_x_dst_list), torch.stack(atk_edge_type_list)


def _load_attack_features_from_patterns(cfg, attack_patterns, max_edges_per_pattern, all_data):
    """Collect attack edge feature tensors by matching hand-crafted TTP patterns.

    Each pattern is a dict with any subset of:
      src_type           : "file" | "subject" | "netflow"
      src_label_contains : substring that must appear in the src node path/cmd
      dst_type           : "file" | "subject" | "netflow"
      dst_label_contains : substring that must appear in the dst node path/cmd
      edge_type          : event name string, e.g. "EVENT_EXECUTE"

    Omitting a field means "match any". At most `max_edges_per_pattern` edges
    are collected per pattern. Duplicates across patterns are de-duplicated.

    all_data is (val_data, test_data) — same structure as in _load_attack_features.
    """
    from pidsmaker.utils.utils import get_indexid2msg, log

    # node_id (int or str) -> [node_type_str, label_str]
    indexid2msg = get_indexid2msg(cfg)
    # Normalise keys to int for fast lookup
    indexid2msg_int = {int(k): v for k, v in indexid2msg.items()}

    rel2id_zero = get_rel2id(cfg, from_zero=True)  # event_name -> 0-based index

    atk_x_src_list, atk_x_dst_list, atk_edge_type_list = [], [], []
    seen = set()

    for pat_idx, pattern in enumerate(attack_patterns):
        src_type      = pattern.get("src_type")
        src_contains  = pattern.get("src_label_contains")
        dst_type      = pattern.get("dst_type")
        dst_contains  = pattern.get("dst_label_contains")
        etype_name    = pattern.get("edge_type")
        etype_idx     = rel2id_zero.get(etype_name) if etype_name else None

        collected = 0
        for split_data in all_data:
            for dataset in split_data:
                for g in dataset:
                    if collected >= max_edges_per_pattern:
                        break
                    g = materialize_batch(g)

                    orig_ei  = to_original_node_ids(g.original_edge_index).cpu()
                    src_ids  = orig_ei[0].tolist()
                    dst_ids  = orig_ei[1].tolist()
                    etypes   = g.edge_type  # (E, num_edge_types)

                    for i, (s_id, d_id) in enumerate(zip(src_ids, dst_ids)):
                        if collected >= max_edges_per_pattern:
                            break
                        uid = (int(s_id), int(d_id), int(g.t[i].item()))
                        if uid in seen:
                            continue

                        s_info = indexid2msg_int.get(int(s_id))
                        d_info = indexid2msg_int.get(int(d_id))
                        if s_info is None or d_info is None:
                            continue

                        s_ntype, s_label = s_info[0], s_info[1]
                        d_ntype, d_label = d_info[0], d_info[1]

                        if src_type     and s_ntype != src_type:             continue
                        if src_contains and src_contains not in s_label:     continue
                        if dst_type     and d_ntype != dst_type:             continue
                        if dst_contains and dst_contains not in d_label:     continue
                        if etype_idx is not None:
                            if etypes[i].argmax().item() != etype_idx:       continue

                        atk_x_src_list.append(g.x_src[i].cpu())
                        atk_x_dst_list.append(g.x_dst[i].cpu())
                        atk_edge_type_list.append(etypes[i].cpu())
                        seen.add(uid)
                        collected += 1

        log(f"  pattern[{pat_idx}] ({pattern}): collected {collected} edges")

    if not atk_x_src_list:
        raise ValueError(
            "predict_edge_supervised (patterns mode): no edges matched any attack_patterns. "
            "Check that pattern fields match the node types and labels in this dataset."
        )

    log(f"predict_edge_supervised: {len(atk_x_src_list)} attack edges collected from {len(attack_patterns)} patterns")
    return torch.stack(atk_x_src_list), torch.stack(atk_x_dst_list), torch.stack(atk_edge_type_list)


def _load_attack_features_from_synthetic(cfg, attack_edges_path):
    """Build attack edge feature tensors from pre-computed synthetic node embeddings.

    During feat_inference, feat_inference_pretrained embeds the synthetic attack node
    labels (which may not exist in the real dataset) and writes them to
    {model_dir}/synthetic_attack_node_embeddings.pt as {(ntype, label): np.ndarray}.

    This function loads that file and constructs x_src, x_dst, edge_type tensors
    with the same format as batch.x_src / batch.x_dst / batch.edge_type, so that
    PredictEdgeSupervised can use them directly for 1:1 oversampling training.
    """
    import yaml
    from pidsmaker.config.pipeline import ROOT_PROJECT_PATH
    from pidsmaker.utils.utils import gen_relation_onehot, log

    if not os.path.isabs(attack_edges_path):
        attack_edges_path = os.path.join(ROOT_PROJECT_PATH, attack_edges_path)

    with open(attack_edges_path) as f:
        data = yaml.safe_load(f)
    attack_edges = data.get("attack_edges", [])

    synth_emb_path = os.path.join(
        cfg.featurization._model_dir, "synthetic_attack_node_embeddings.pt"
    )
    if not os.path.exists(synth_emb_path):
        raise FileNotFoundError(
            f"predict_edge_supervised (synthetic mode): embeddings file not found: {synth_emb_path}\n"
            "Re-run feat_inference so that synthetic attack node embeddings are computed first."
        )
    synth_embs = torch.load(synth_emb_path, map_location="cpu", weights_only=False)  # {(ntype, label): np.ndarray}

    ntype2oh = gen_relation_onehot(get_node_map(cfg))    # {type_str -> 1-D LongTensor}
    etype2oh = gen_relation_onehot(get_rel2id(cfg))   # {event_str -> 1-D LongTensor}

    node_feats_str = cfg.batching.node_features
    selected_node_feats = [f.strip() for f in node_feats_str.replace("-", ",").split(",")]

    atk_x_src_list, atk_x_dst_list, atk_edge_type_list = [], [], []

    for edge in attack_edges:
        src_type  = edge["src_type"]
        src_label = edge["src_label"]
        etype_str = edge["edge_type"]
        dst_type  = edge["dst_type"]
        dst_label = edge["dst_label"]

        src_key = (src_type, src_label)
        dst_key = (dst_type, dst_label)

        if src_key not in synth_embs:
            raise KeyError(
                f"predict_edge_supervised (synthetic mode): no embedding for src node {src_key}. "
                "Re-run feat_inference."
            )
        if dst_key not in synth_embs:
            raise KeyError(
                f"predict_edge_supervised (synthetic mode): no embedding for dst node {dst_key}. "
                "Re-run feat_inference."
            )

        src_emb = torch.from_numpy(synth_embs[src_key]).float()
        dst_emb = torch.from_numpy(synth_embs[dst_key]).float()

        x_src_parts, x_dst_parts = [], []
        for feat in selected_node_feats:
            if feat == "node_emb":
                x_src_parts.append(src_emb)
                x_dst_parts.append(dst_emb)
            elif feat == "node_type":
                x_src_parts.append(ntype2oh[src_type].float())
                x_dst_parts.append(ntype2oh[dst_type].float())
            elif feat in ("only_ones", "edges_distribution"):
                raise ValueError(
                    f"predict_edge_supervised (synthetic mode): node feature '{feat}' "
                    "is not supported for synthetic edges."
                )

        atk_x_src_list.append(torch.cat(x_src_parts))
        atk_x_dst_list.append(torch.cat(x_dst_parts))
        atk_edge_type_list.append(etype2oh[etype_str].float())

    log(f"predict_edge_supervised: {len(atk_x_src_list)} synthetic attack edges loaded from '{attack_edges_path}'")
    return torch.stack(atk_x_src_list), torch.stack(atk_x_dst_list), torch.stack(atk_edge_type_list)


def encoder_out_dim(cfg):
    """Size of the node embeddings `h` returned by the encoder."""
    if "magic_gat" in cfg.training.encoder.used_methods:
        # MAGIC's encoder returns the concatenation of all its layers
        n_layers = cfg.training.encoder.magic_gat.num_layers
        return (n_layers - 1) * cfg.training.node_hid_dim + cfg.training.node_out_dim
    return cfg.training.node_out_dim


def objective_factory(cfg, in_dim, graph_reindexer, device, objective_cfg=None, all_data=None, edge_dim=None):
    if objective_cfg is None:
        objective_cfg = cfg.training.decoder
    # Size of the node embeddings `h` given to the decoders
    node_out_dim = encoder_out_dim(cfg)
    node_hid_dim = cfg.training.node_hid_dim

    entity_map = get_node_map(cfg, from_zero=True)
    event_map = get_rel2id(cfg, from_zero=True)

    objectives = []
    for objective in map(lambda x: x.strip(), objective_cfg.used_methods.split(",")):
        method = getattr(getattr(objective_cfg, objective.strip()), "decoder")

        if objective not in OBJECTIVES_WITHOUT_DECODER and not decoder_matches_objective(
            decoder=method, objective=objective
        ):
            raise ValueError(f"Decoder {method} doesn't match with objective {objective}")

        if objective == "reconstruct_node_features":
            loss_fn = recon_loss_fn_factory(objective_cfg.reconstruct_node_features.loss)

            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=in_dim, device=device
            )
            objectives.append(NodeFeatReconstruction(decoder=decoder, loss_fn=loss_fn))

        elif objective == "reconstruct_node_embeddings":
            loss_fn = recon_loss_fn_factory(objective_cfg.reconstruct_node_embeddings.loss)

            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=node_out_dim, device=device
            )
            objectives.append(NodeEmbReconstruction(decoder=decoder, loss_fn=loss_fn))

        elif objective == "reconstruct_edge_embeddings":
            loss_fn = recon_loss_fn_factory(objective_cfg.reconstruct_edge_embeddings.loss)

            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=node_out_dim * 2, device=device
            )
            objectives.append(
                EdgeEmbReconstruction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                )
            )

        elif objective == "predict_edge_type":
            loss = objective_cfg.predict_edge_type.loss or "cross_entropy"
            version = objective_cfg.predict_edge_type.AMS.version
            margin = objective_cfg.predict_edge_type.AMS.margin
            scale = objective_cfg.predict_edge_type.AMS.scale
            
            num_edge_types = get_num_edge_type(cfg)
            decoder_out_dim = node_out_dim if loss =="AMS" else num_edge_types
            
            multi_edge = False
            loss_fn = categorical_loss_fn_factory("BCE") if multi_edge else \
                special_categorical_loss_fn_factory(
                    loss, out_dim=decoder_out_dim, num_classes=num_edge_types, version=version, margin=margin, scale=scale)
            
            balanced_loss = objective_cfg.predict_edge_type.balanced_loss
            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=decoder_out_dim, device=device
            )
            objectives.append(
                EdgeTypePrediction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                    balanced_loss=balanced_loss,
                    edge_type_dim=num_edge_types,
                    # BCE is computed on the one-hot edge types, not on class indices
                    multi_edge=multi_edge or loss == "BCE",
                )
            )

        elif objective == "predict_node_type":
            loss_fn = categorical_loss_fn_factory("cross_entropy")
            balanced_loss = objective_cfg.predict_node_type.balanced_loss

            # The decoder predicts one logit per node type
            decoder = decoder_factory(
                method,
                objective,
                cfg,
                in_dim=node_out_dim,
                out_dim=cfg.dataset.num_node_types,
                device=device,
            )
            objectives.append(
                NodeTypePrediction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                    balanced_loss=balanced_loss,
                    node_type_dim=cfg.dataset.num_node_types,
                )
            )

        elif objective == "predict_process_tag":
            node_classes, num_known = process_tag_classes_from_cfg(cfg)
            # One logit per process tag seen in training, plus one for the unknown tags
            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=num_known + 1, device=device
            )
            objectives.append(
                ProcessTagPrediction(
                    decoder=decoder,
                    node_classes=node_classes,
                    num_known=num_known,
                    balanced_loss=objective_cfg.predict_process_tag.balanced_loss,
                    detection=(objective_cfg.predict_process_tag.detection or "loss").strip(),
                )
            )

        elif objective == "reconstruct_masked_features":
            mask_rate = objective_cfg.reconstruct_masked_features.mask_rate

            loss_fn = recon_loss_fn_factory(objective_cfg.reconstruct_masked_features.loss)

            decoder = decoder_factory(
                method,
                objective,
                cfg,
                in_dim=node_out_dim,
                out_dim=in_dim,
                device=device,
                edge_dim=edge_dim,
            )
            objectives.append(
                GMAEFeatReconstruction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                    mask_rate=mask_rate,
                    embed_dim=in_dim,  # Node feature dimension for mask_token
                )
            )

        elif objective == "predict_masked_struct":
            loss_fn = categorical_loss_fn_factory(objective_cfg.predict_masked_struct.loss)

            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim * 2, out_dim=1, device=device
            )
            objectives.append(
                GMAEStructPrediction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                    max_samples=objective_cfg.predict_masked_struct.max_samples,
                )
            )

        elif objective == "one_class":
            oc = objective_cfg.one_class
            decoder = decoder_factory(
                method, objective, cfg, in_dim=node_out_dim, out_dim=node_out_dim, device=device
            )
            objectives.append(
                OneClass(
                    decoder=decoder,
                    embed_dim=node_out_dim,
                    beta=oc.beta,
                    eps=oc.eps,
                    warmup=oc.warmup,
                    num_node_types=cfg.dataset.num_node_types,
                )
            )

        elif objective == "detect_edge_few_shot":
            classes = 2
            decoder = decoder_factory(
                method,
                objective,
                cfg,
                in_dim=node_out_dim,
                out_dim=classes,
                device=device,
                objective_cfg=objective_cfg,
            )

            objectives.append(
                FewShotEdgeDetection(
                    decoder=decoder,
                    loss_fn=categorical_loss_fn_factory("cross_entropy"),
                )
            )

        elif objective == "autoencode_edge_embeddings":
            use_edge_feats = bool(objective_cfg.autoencode_edge_embeddings.use_edge_feats)
            if use_edge_feats and not edge_dim:
                raise ValueError(
                    "autoencode_edge_embeddings.use_edge_feats requires edge features "
                    "(`batching.edge_features`)."
                )
            objectives.append(
                EdgeEmbAutoencoder(
                    node_dim=node_out_dim,
                    hid_dim=node_hid_dim,
                    edge_dim=edge_dim or 0,
                    use_edge_feats=use_edge_feats,
                )
            )

        elif objective == "deep_graph_infomax":
            objectives.append(
                DeepGraphInfomax(
                    embed_dim=node_out_dim,
                    pca_components=objective_cfg.deep_graph_infomax.pca_components or 8,
                )
            )

        elif objective == "predict_edge_contrastive":
            predict_edge_method = objective_cfg.predict_edge_contrastive.decoder.strip()

            if predict_edge_method == "inner_product":
                edge_decoder = EdgeInnerProductDecoder(
                    dropout=objective_cfg.predict_edge_contrastive.inner_product.dropout,
                    negate=bool(objective_cfg.predict_edge_contrastive.inner_product.negate),
                )

            else:
                edge_decoder = decoder_factory(
                    method,
                    objective,
                    cfg,
                    in_dim=node_out_dim,
                    out_dim=1,
                    device=device,
                    objective_cfg=objective_cfg,
                )

            loss_name = (objective_cfg.predict_edge_contrastive.loss or "bce").strip()
            if loss_name == "ap":
                margin = objective_cfg.predict_edge_contrastive.ap_margin or 0.8
                loss_fn = lambda pos, neg, **kw: ap_contrastive(pos, neg, margin=margin, **kw)
            elif loss_name == "bpr":
                loss_fn = bpr_contrastive
            else:
                loss_fn = bce_contrastive

            objectives.append(
                EdgeContrastivePrediction(
                    decoder=edge_decoder,
                    loss_fn=loss_fn,
                    graph_reindexer=graph_reindexer,
                    neg_sampling=(objective_cfg.predict_edge_contrastive.neg_sampling or "shuffle_dst").strip(),
                    neg_ratio=objective_cfg.predict_edge_contrastive.neg_ratio or 1.0,
                )
            )

        elif objective == "predict_edge_supervised":
            obj_cfg = objective_cfg.predict_edge_supervised

            mode = obj_cfg.mode.strip()
            if mode == "synthetic":
                atk_x_src, atk_x_dst, atk_edge_type = _load_attack_features_from_synthetic(
                    cfg,
                    attack_edges_path=obj_cfg.attack_edges_path,
                )
            else:
                if all_data is None:
                    raise ValueError(
                        f"predict_edge_supervised (mode='{mode}') requires val/test data. "
                        "Pass all_data=(val_data, test_data) to build_model()."
                    )
                if mode == "scores":
                    atk_x_src, atk_x_dst, atk_edge_type = _load_attack_features(
                        cfg,
                        edge_scores_path=obj_cfg.edge_scores_path,
                        top_n=obj_cfg.top_n_attacks,
                        all_data=all_data,
                    )
                elif mode == "patterns":
                    atk_x_src, atk_x_dst, atk_edge_type = _load_attack_features_from_patterns(
                        cfg,
                        attack_patterns=obj_cfg.attack_patterns,
                        max_edges_per_pattern=obj_cfg.max_edges_per_pattern,
                        all_data=all_data,
                    )
                else:
                    raise ValueError(
                        f"predict_edge_supervised: unknown mode '{mode}'. Use 'scores', 'patterns', or 'synthetic'."
                    )

            # Decoder input = [x_src | edge_type] and [x_dst | edge_type]
            edge_type_dim = get_num_edge_type(cfg)
            supervised_in_dim = in_dim + edge_type_dim
            decoder = decoder_factory(
                method, objective, cfg, in_dim=supervised_in_dim, out_dim=1, device=device
            )
            objectives.append(
                PredictEdgeSupervised(
                    decoder=decoder,
                    atk_x_src=atk_x_src.to(device),
                    atk_x_dst=atk_x_dst.to(device),
                    atk_edge_type=atk_edge_type.to(device),
                    pos_weight=obj_cfg.pos_weight,
                )
            )

        elif objective == "predict_snapshot_embedding":
            objectives.append(
                SnapshotEmbeddingPrediction(
                    rsg_vectors=load_graph2vec_rsg_vectors(cfg),
                    top_k=objective_cfg.predict_snapshot_embedding.top_k or 0,
                )
            )

        else:
            raise ValueError(f"Invalid objective {objective}")

    # We wrap objectives into this class to calculate some metrics on validation set easily
    # This is useful only if use_few_shot is True
    is_edge_type_prediction = objective_cfg.used_methods.strip() == "predict_edge_type"
    objective_names = [o.strip() for o in objective_cfg.used_methods.split(",")]
    objectives = [
        ValidationWrapper(
            objective,
            graph_reindexer,
            is_edge_type_prediction,
            use_few_shot=cfg.training.decoder.use_few_shot,
        )
        for objective in objectives
    ]
    for name, objective in zip(objective_names, objectives):
        objective.is_node_level = name in OBJECTIVES_NODE_LEVEL

    return objectives


def check_snapshot_batching(cfg):
    """Snapshot-level components (ProGrapher) need one graph per time window."""
    batching = cfg.batching
    methods = {
        "global_batching.used_method": batching.global_batching.used_method,
        "intra_graph_batching.used_methods": batching.intra_graph_batching.used_methods,
        "inter_graph_batching.used_method": batching.inter_graph_batching.used_method,
    }
    batched = [f"batching.{k}={v}" for k, v in methods.items() if (v or "none").strip() != "none"]
    if batched:
        raise ValueError(
            "The `textrcnn` encoder embeds each time window as a whole (one snapshot per graph): "
            f"set {', '.join(batched)} to `none`."
        )
    if cfg.featurization.used_method.strip() != "graph2vec":
        raise ValueError(
            "The `textrcnn` encoder predicts graph2vec snapshot embeddings: it requires "
            "`featurization.used_method=graph2vec`."
        )


def load_graph2vec_rsg_vectors(cfg):
    """(V, d) output vectors of the rooted subgraphs of the graph2vec model (ProGrapher)."""
    from gensim.models.doc2vec import Doc2Vec

    from pidsmaker.featurization.featurization_methods.featurization_graph2vec import MODEL_FILE

    if cfg.featurization.used_method.strip() != "graph2vec":
        raise ValueError(
            "The `predict_snapshot_embedding` objective requires `featurization.used_method=graph2vec`."
        )
    model = Doc2Vec.load(os.path.join(cfg.featurization._model_dir, MODEL_FILE))
    return torch.from_numpy(model.syn1neg.copy())


def few_shot_decoder_factory(cfg, graph_reindexer, device, objective_cfg=None):
    """Build few-shot detection decoder if enabled.

    Args:
        cfg: Configuration object
        graph_reindexer: Graph reindexing utility
        device: PyTorch device
        objective_cfg: Objective-specific config (optional)

    Returns:
        nn.ModuleList or None: Few-shot objectives if enabled, else None
    """
    if not cfg.training.decoder.use_few_shot:
        return None

    node_out_dim = encoder_out_dim(cfg)
    objective_cfg = cfg.training.decoder.few_shot.decoder

    objective = objective_factory(
        cfg,
        in_dim=node_out_dim,
        graph_reindexer=graph_reindexer,
        device=device,
        objective_cfg=objective_cfg,
    )
    return nn.ModuleList(objective)


def edge_decoder_factory(edge_decoder, in_dim):
    """Build edge decoder (MLP or none).

    Args:
        edge_decoder: Decoder type string
        in_dim: Input dimension

    Returns:
        nn.Module or None: Edge decoder module
    """
    if edge_decoder == "MLP":
        return nn.Sequential(
            nn.Linear(in_dim, in_dim * 2),
            nn.ReLU(),
            nn.Linear(in_dim * 2, in_dim),
        )
    elif edge_decoder == "none":
        return None

    raise ValueError(f"Invalid edge decoder {edge_decoder}")


def recon_loss_fn_factory(loss: str):
    """Create reconstruction loss function (SCE, MSE, MAE, etc.).

    Args:
        loss: Loss function name

    Returns:
        Loss function

    Raises:
        ValueError: If loss function name is invalid
    """
    if loss == "SCE":
        return sce_loss
    if loss == "MSE":
        return mse_loss
    if loss == "MSE_sum":
        return mse_loss_sum
    if loss == "MAE":
        return mae_loss
    if loss == "none":
        return nn.Identity()
    raise ValueError(f"Invalid loss function {loss}")


def categorical_loss_fn_factory(loss: str):
    """Create categorical loss function (cross_entropy or BCE).

    Args:
        loss: Loss function name

    Returns:
        Loss function

    Raises:
        ValueError: If loss function name is invalid
    """
    if loss == "cross_entropy":
        return cross_entropy
    if loss == "BCE":
        return binary_cross_entropy
    raise ValueError(f"Invalid loss function {loss}")

def special_categorical_loss_fn_factory(loss: str, out_dim: int, num_classes: int, version, margin, scale):
    if loss == "AMS":
        if version == 1:
            return AdMSoftmaxLoss(emb_dim=out_dim, num_classes=num_classes, margin=margin, scale=scale)
        elif version == 2:
            return AMSoftmax(emb_dim=out_dim, num_classes=num_classes, margin=margin, scale=scale)
        raise ValueError(f"Invalid version {version}")
    
    return categorical_loss_fn_factory(loss)

def parse_int_list(value):
    """Parses a list of integers given as `32,16` (read as a tuple by the config), `32` or a list."""
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(v) for v in str(value).strip("()[] ").split(",") if v.strip()]


def activation_fn_factory(activation: str):
    """Create activation function (sigmoid, relu, tanh, prelu, etc.).

    Args:
        activation: Activation function name

    Returns:
        nn.Module: Activation function

    Raises:
        ValueError: If activation function name is invalid
    """
    if activation == "sigmoid":
        return nn.Sigmoid()
    if activation == "relu":
        return nn.ReLU()
    if activation == "tanh":
        return nn.Tanh()
    if activation == "prelu":
        return nn.PReLU()
    if activation == "none":
        return nn.Identity()
    raise ValueError(f"Invalid activation function {activation}")


def optimizer_factory(cfg, parameters):
    lr = cfg.training.lr
    weight_decay = cfg.training.weight_decay
    stable = cfg.training.stable_optim

    if stable:
        return torch.optim.AdamW(
            parameters, lr=lr, betas=(0.9, 0.99), eps=1e-10,
            weight_decay=0.02,
        )
    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


def optimizer_few_shot_factory(cfg, parameters):
    """Create Adam optimizer for few-shot learning with separate hyperparameters.

    Args:
        cfg: Configuration with few-shot specific lr and weight_decay
        parameters: Few-shot decoder parameters to optimize

    Returns:
        torch.optim.Adam: Configured optimizer
    """
    lr = cfg.training.decoder.few_shot.lr_few_shot
    weight_decay = cfg.training.decoder.few_shot.weight_decay_few_shot

    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


def early_stop_tracker_factory(cfg):
    """Build the per-type validation early-stop tracker used by the training loop.

    Returns None when no such tracker is configured. OCR-APT's is currently the only
    implementation; imported locally to avoid a cycle with `detection.training_methods`.

    Args:
        cfg: Configuration, checked for `training.ocrapt_early_stop.enabled`

    Returns:
        A tracker exposing `after_eval_epoch(cfg, model, train_data, epoch) -> bool`, or None
    """
    from pidsmaker.detection.training_methods.ocrapt_early_stop import OCRAPTEarlyStop

    ocrapt_cfg = getattr(cfg.training, "ocrapt_early_stop", None)
    if ocrapt_cfg is None or not ocrapt_cfg.enabled:
        return None

    return OCRAPTEarlyStop(
        num_node_types=cfg.dataset.num_node_types,
        patience=ocrapt_cfg.patience,
        min_delta=ocrapt_cfg.min_delta,
        max_delta=ocrapt_cfg.max_delta,
    )


def node_scorer_factory(cfg):
    """Build the scorer of the nodes of node-level objectives, at inference and evaluation.

    ThreaTrace, FLASH and MAGIC threshold scores of their own, computed at inference (see
    `pidsmaker.detection.node_scoring`); the other threshold methods threshold the node losses.

    Args:
        cfg: Configuration, checked for `evaluation.node_evaluation.threshold_method`

    Returns:
        A `NodeScorer`
    """
    scorers = {"threatrace": ThreaTraceScorer, "flash": FlashScorer, "magic": MagicScorer}
    return scorers.get(cfg.evaluation.node_evaluation.threshold_method, NodeScorer)(cfg)


def get_dimensions_from_data_sample(data):
    """Extract dimensions from data sample for model initialization.

    Args:
        data: Data batch sample with node and edge features

    Returns:
        tuple: (msg_dim, edge_dim, in_dim) dimensions
    """
    edge_dim = data.edge_feats.shape[1] if hasattr(data, "edge_feats") else None
    msg_dim = data.msg.shape[1] if hasattr(data, "msg") else edge_dim
    in_dim = data.x_src.shape[1] if hasattr(data, "x_src") else data.x.shape[1]

    return msg_dim, edge_dim, in_dim


def get_edge_dim(cfg, msg_dim):
    """Calculate edge feature dimension based on configured edge features.

    Edge features can include: edge_type, edge_type_triplet, msg, time_encoding.

    Args:
        cfg: Configuration with batching.edge_features specification
        msg_dim: Message dimension

    Returns:
        int: Total edge feature dimension

    Raises:
        TypeError: If time_encoding used without TGN
        ValueError: If invalid edge feature specified
    """
    edge_dim = 0
    edge_features = list(map(lambda x: x.strip(), cfg.batching.edge_features.split(",")))
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    tgn_memory_dim = cfg.training.encoder.tgn.tgn_memory_dim

    for edge_feat in edge_features:
        if edge_feat in ["edge_type", "edge_type_triplet"]:
            edge_dim += get_num_edge_type(cfg)
        elif edge_feat == "msg":
            edge_dim += msg_dim
        elif edge_feat == "time_encoding":
            if not use_tgn:
                raise TypeError("Edge feature `time_encoding` is only available if TGN is used.")
            edge_dim += tgn_memory_dim
        elif edge_feat == "edge_attrs":
            edge_dim += get_edge_attrs_dim(cfg)
        elif edge_feat == "none":
            pass
        else:
            raise ValueError(f"Invalid edge feature {edge_feat}")

    return edge_dim
