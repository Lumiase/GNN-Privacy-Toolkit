config = {
    # Overall-module ablation switches.  Production FedCGP keeps all three
    # enabled; experiment runners may override them one run at a time.
    "enable_community_detection": True,
    "enable_generator": True,
    "enable_personalized_aggregation": True,

    # Evaluation protocol.  ``legacy`` preserves the historical behaviour:
    # generator rounds evaluate the just-aggregated global/community model
    # and personalized rounds evaluate the just-aggregated personalized
    # model.  ``local_post_train_original`` evaluates the model that remains
    # in each client immediately after its local update, always on the
    # unchanged input graph.  Experiment runners opt into the latter without
    # changing the default behaviour of existing scripts.
    "evaluation_protocol": "legacy",

    # Phase 1: FedAvg warmup
    "fedavg_pretrain_rounds": 10,

    # Phase 2: Community detection (reused from FedCPG config)
    "community_view_weights": {
        "class_residual": 0.35,
        "semantic_residual": 0.15,
        "label_distribution": 0.20,
        "degree_distribution": 0.20,
        "embedding_variance": 0.10,
    },
    "community_degree_hist_bins": 8,
    # None means automatic bounds based on the number of clients:
    # K_min=max(2, ceil(N/4)), K_max=max(K_min, ceil(N/2)) for N>=3.
    "community_min_communities": None,
    "community_max_communities": None,
    "community_allow_singleton": True,
    "community_max_size": None,
    "community_size_balance_weight": 0.05,
    "community_min_silhouette": 0.05,
    "community_min_similarity_gap": 0.02,
    "community_singleton_penalty": 0.05,
    "community_gap_weight": 0.5,
    "community_forced_num_communities": None,
    "community_min_size": 1,

    # Phase 3: Generator training (based on FedSage+)
    "gen_rounds": 20,
    "hidden_portion": 0.5,
    "latent_dim": 128,
    "max_pred": 5,
    "num_missing_trade_off": 1.0,
    "missing_feat_trade_off": 1.0,
    "cls_trade_off": 1.0,
    "cross_client_feat_trade_off": 1.0,
    # Keep the total local epoch budget unchanged: the final epoch of every
    # generator round fine-tunes the classifier on the repaired full graph.
    "generator_classifier_finetune_epochs": 1,

    # Graph completion is deliberately conservative.  The generator is
    # trained on an artificial node-hiding task, so its raw degree prediction
    # is not a calibrated estimate of the real number of cross-client edges.
    "fill_degree_threshold": 1.0,
    "fill_max_nodes_ratio": 0.25,
    "fill_max_added_nodes_ratio": 0.50,

    # Phase 4: Personalized aggregation (soft community reward mechanism)
    # 10 warm-up rounds + one detection-only round + 20 generator rounds.
    "personalization_start_round": 31,
    "similarity_method": "community_constrained",
    "similarity_fusion_weight": 0.5,
    "agg_norm": "exp",
    "norm_scale": 10,  # tau: original similarity amplification factor
    "community_beta": 1.0,  # beta: community bonus strength; 0 = no bonus, larger = stronger community preference
    "l1_mask_reg": 1e-3,
    "l2_weight_reg": 1e-3,
    "n_proxy_graphs": 5,

    # Model settings
    "model_type": "locsage_plus",
}


def configure_model_extractor(args):
    args.model = ["sage"]
