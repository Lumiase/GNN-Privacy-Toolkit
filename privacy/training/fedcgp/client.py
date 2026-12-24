import torch
import torch.nn as nn
import numpy as np
import copy
import torch.nn.functional as F
from scipy.spatial.distance import cosine
from openfgl.flcore.base import BaseClient
from openfgl.flcore.fedcgp.fedcgp_config import config
from openfgl.flcore.fedsage_plus.locsage_plus import LocSAGEPlus
from openfgl.flcore.fedsage_plus._utils import greedy_loss
from openfgl.data.simulation import get_subgraph_pyg_data
from openfgl.utils.metrics import compute_supervised_metrics


class FedCGPClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedCGPClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device, personalized=True
        )
        self.task.load_custom_model(
            LocSAGEPlus(
                input_dim=self.task.num_feats,
                hid_dim=self.args.hid_dim,
                latent_dim=config["latent_dim"],
                output_dim=self.task.num_global_classes,
                max_pred=config["max_pred"],
                dropout=self.args.dropout,
            )
        )

        self.splitted_impaired_data = None
        self.num_missing = None
        self.missing_feat = None
        self.original_neighbors = None
        self.impaired_neighbors = None
        self.splitted_filled_data = None

        self.class_mean_embedding = {}
        self.class_node_count = {}
        self.client_mean_embedding = None
        self.client_embedding_variance = None
        self.degree_histogram = None
        self.client_node_count = 0

        self.prev_w = None
        self.phase = -1

        self._cached_targets = []
        self._cached_community_clients = []
        self._external_filled_data_cache = {}

        self._init_impaired_subgraph()

    def _init_impaired_subgraph(self):
        self.splitted_impaired_data, self.num_missing, self.missing_feat, \
            self.original_neighbors, self.impaired_neighbors = self.get_impaired_subgraph()

    def get_impaired_subgraph(self):
        hide_len = int(config["hidden_portion"] * (self.task.val_mask).sum())
        could_hide_ids = self.task.val_mask.nonzero().squeeze().tolist()
        if hide_len > 0 and len(could_hide_ids) > 0:
            hide_ids = np.random.choice(could_hide_ids, hide_len, replace=False)
        else:
            hide_ids = []
        all_ids = list(range(self.task.num_samples))
        remained_ids = list(set(all_ids) - set(hide_ids))

        impaired_subgraph = get_subgraph_pyg_data(
            global_dataset=self.task.data, node_list=remained_ids
        )
        impaired_subgraph = impaired_subgraph.to(self.device)

        impaired_train_mask = torch.zeros(impaired_subgraph.x.shape[0], dtype=torch.bool, device=self.device)
        impaired_val_mask = torch.zeros(impaired_subgraph.x.shape[0], dtype=torch.bool, device=self.device)
        impaired_test_mask = torch.zeros(impaired_subgraph.x.shape[0], dtype=torch.bool, device=self.device)

        for impaired_id in range(impaired_subgraph.x.shape[0]):
            original_id = impaired_subgraph.global_map[impaired_id]
            if self.task.train_mask[original_id]:
                impaired_train_mask[impaired_id] = True
            if self.task.val_mask[original_id]:
                impaired_val_mask[impaired_id] = True
            if self.task.test_mask[original_id]:
                impaired_test_mask[impaired_id] = True

        splitted_impaired_data = {
            "data": impaired_subgraph,
            "train_mask": impaired_train_mask,
            "val_mask": impaired_val_mask,
            "test_mask": impaired_test_mask,
        }

        num_missing_list = []
        missing_feat_list = []

        original_neighbors = {
            node_id: set() for node_id in range(self.task.data.x.shape[0])
        }
        for edge_id in range(self.task.data.edge_index.shape[1]):
            source = self.task.data.edge_index[0, edge_id].item()
            target = self.task.data.edge_index[1, edge_id].item()
            if source != target:
                original_neighbors[source].add(target)
                original_neighbors[target].add(source)

        impaired_neighbors = {
            node_id: set() for node_id in range(impaired_subgraph.x.shape[0])
        }
        for edge_id in range(impaired_subgraph.edge_index.shape[1]):
            source = impaired_subgraph.edge_index[0, edge_id].item()
            target = impaired_subgraph.edge_index[1, edge_id].item()
            if source != target:
                impaired_neighbors[source].add(target)
                impaired_neighbors[target].add(source)

        for impaired_id in range(impaired_subgraph.x.shape[0]):
            original_id = impaired_subgraph.global_map[impaired_id]
            num_original_neighbor = len(original_neighbors[original_id])
            num_impaired_neighbor = len(impaired_neighbors[impaired_id])

            impaired_neighbor_in_original = set()
            for impaired_neighbor in impaired_neighbors[impaired_id]:
                impaired_neighbor_in_original.add(
                    impaired_subgraph.global_map[impaired_neighbor]
                )

            num_missing_neighbors = num_original_neighbor - num_impaired_neighbor
            num_missing_list.append(num_missing_neighbors)
            missing_neighbors = (
                original_neighbors[original_id] - impaired_neighbor_in_original
            )

            if num_missing_neighbors == 0:
                current_missing_feat = torch.zeros(
                    (config["max_pred"], self.task.num_feats)
                ).to(self.device)
            else:
                if num_missing_neighbors <= config["max_pred"]:
                    zeros = torch.zeros(
                        (
                            max(0, config["max_pred"] - num_missing_neighbors),
                            self.task.num_feats,
                        )
                    ).to(self.device)
                    current_missing_feat = torch.vstack(
                        (
                            self.task.data.x[list(missing_neighbors)],
                            zeros,
                        )
                    ).view(config["max_pred"], self.task.num_feats)
                else:
                    current_missing_feat = self.task.data.x[
                        list(missing_neighbors)[: config["max_pred"]]
                    ].view(config["max_pred"], self.task.num_feats)

            missing_feat_list.append(current_missing_feat)

        num_missing_tensor = torch.tensor(
            num_missing_list, dtype=torch.float, device=self.device
        )
        missing_feat_tensor = torch.stack(missing_feat_list, dim=0)

        return (
            splitted_impaired_data,
            num_missing_tensor,
            missing_feat_tensor,
            original_neighbors,
            impaired_neighbors,
        )

    def _select_fill_counts(self, pred_degree, num_nodes):
        """Turn raw degree predictions into a conservative completion budget.

        The self-supervised hiding task tends to overestimate real boundary
        loss when applied to the full graph.  Keep only confident nodes and
        cap both the number of repaired source nodes and the total number of
        generated nodes.
        """
        scores = pred_degree.reshape(-1)[:num_nodes].detach()
        threshold = float(config.get("fill_degree_threshold", 1.0))
        counts = torch.floor(scores).to(torch.long)
        counts = counts.clamp(min=0, max=int(config["max_pred"]))
        counts[scores < threshold] = 0

        max_sources = max(
            0,
            int(np.ceil(float(config.get("fill_max_nodes_ratio", 0.25)) * num_nodes)),
        )
        candidate_ids = torch.nonzero(counts > 0, as_tuple=False).reshape(-1)
        if candidate_ids.numel() > max_sources:
            ranked = torch.argsort(scores[candidate_ids], descending=True)
            keep = candidate_ids[ranked[:max_sources]]
            keep_mask = torch.zeros(num_nodes, dtype=torch.bool, device=counts.device)
            keep_mask[keep] = True
            counts[~keep_mask] = 0

        max_added = max(
            0,
            int(np.ceil(float(config.get("fill_max_added_nodes_ratio", 0.50)) * num_nodes)),
        )
        if int(counts.sum().item()) > max_added:
            limited = torch.zeros_like(counts)
            ranked_nodes = torch.argsort(scores, descending=True)
            remaining = max_added
            for node_id in ranked_nodes.tolist():
                if remaining <= 0:
                    break
                take = min(int(counts[node_id].item()), remaining)
                if take > 0:
                    limited[node_id] = take
                    remaining -= take
            counts = limited
        return counts

    def get_filled_subgraph(self, splitted_data=None):
        was_training = self.task.model.training
        self.task.model.eval()
        with torch.no_grad():
            # The impaired graph is only a self-supervised training view for
            # NeighGen.  Completion starts from the graph that will actually
            # be used for inference (local by default, or an explicitly
            # supplied external/global split).
            if splitted_data is None:
                splitted_data = {
                    "data": self.task.data,
                    "train_mask": self.task.train_mask,
                    "val_mask": self.task.val_mask,
                    "test_mask": self.task.test_mask,
                }
            model_device = next(self.task.model.parameters()).device
            data = splitted_data["data"].to(model_device)

            # Run only NeighGen here.  Calling LocSAGEPlus.forward would first
            # build an uncapped temporary graph, defeating the conservative
            # completion budget below and wasting substantial memory.
            _, node_encoding = self.task.model.neighGen.encoder(data)
            pred_degree = self.task.model.neighGen.dGen(node_encoding).reshape(-1)
            pred_neig_feat = self.task.model.neighGen.fGen(node_encoding)

            num_original_nodes = data.x.shape[0]
            pred_degree = pred_degree.reshape(-1)[:num_original_nodes]
            pred_neig_feat = pred_neig_feat[:num_original_nodes]
            fill_counts = self._select_fill_counts(pred_degree, num_original_nodes)

            filled_data = data.clone()
            filled_edge_index = data.edge_index.clone()
            filled_x = data.x.clone()
            filled_y = data.y.clone()

            train_mask = self._coerce_bool_mask(
                splitted_data.get("train_mask"), num_original_nodes, model_device
            )
            val_mask = self._coerce_bool_mask(
                splitted_data.get("val_mask"), num_original_nodes, model_device
            )
            test_mask = self._coerce_bool_mask(
                splitted_data.get("test_mask"), num_original_nodes, model_device
            )

            total_new_nodes = 0
            for node_id in range(num_original_nodes):
                k = int(fill_counts[node_id].item())
                total_new_nodes += k

            if total_new_nodes > 0:
                new_nodes = []
                new_edges = []
                new_node_id_start = filled_x.shape[0]

                for node_id in range(num_original_nodes):
                    k = int(fill_counts[node_id].item())
                    if k > 0:
                        for pred_idx in range(k):
                            new_node_id = new_node_id_start + len(new_nodes)
                            new_nodes.append(pred_neig_feat[node_id, pred_idx])
                            new_edges.append([new_node_id, node_id])
                            new_edges.append([node_id, new_node_id])

                if new_nodes:
                    new_nodes_tensor = torch.stack(new_nodes, dim=0)
                    filled_x = torch.cat([filled_x, new_nodes_tensor], dim=0)
                    num_new = new_nodes_tensor.shape[0]
                    # Generated nodes are never selected by any supervised
                    # mask, but y must still match the total node count.
                    filled_y = torch.cat(
                        [
                            filled_y,
                            torch.zeros(
                                num_new,
                                dtype=filled_y.dtype,
                                device=model_device,
                            ),
                        ],
                        dim=0,
                    )
                    train_mask = torch.cat([train_mask, torch.zeros(num_new, dtype=torch.bool, device=model_device)])
                    val_mask = torch.cat([val_mask, torch.zeros(num_new, dtype=torch.bool, device=model_device)])
                    test_mask = torch.cat([test_mask, torch.zeros(num_new, dtype=torch.bool, device=model_device)])

                    if new_edges:
                        new_edges_tensor = torch.tensor(
                            new_edges, dtype=torch.long, device=model_device
                        ).t().contiguous()
                        filled_edge_index = torch.cat(
                            [filled_edge_index, new_edges_tensor], dim=1
                        )

                filled_data.x = filled_x
                filled_data.y = filled_y
                filled_data.edge_index = filled_edge_index

            if was_training:
                self.task.model.train()
            return {
                "data": filled_data,
                "train_mask": train_mask,
                "val_mask": val_mask,
                "test_mask": test_mask,
            }

    def get_custom_loss_fn(self):
        if self.phase == 0:
            def custom_loss_fn(embedding, logits, label, mask):
                pred_degree = self.task.model.output_pred_degree
                pred_neig_feat = self.task.model.output_pred_neig_feat

                num_impaired_nodes = self.splitted_impaired_data["data"].x.shape[0]
                impaired_logits = logits[:num_impaired_nodes]

                loss_train_missing = F.smooth_l1_loss(
                    pred_degree[mask], self.num_missing[mask]
                )
                loss_train_feat = greedy_loss(
                    pred_neig_feat[mask],
                    self.missing_feat[mask],
                    pred_degree[mask],
                    self.num_missing[mask],
                    max_pred=config["max_pred"],
                )
                loss_train_label = F.cross_entropy(
                    impaired_logits[mask], label[mask]
                )

                loss_other = torch.zeros((), device=self.device)
                local_pred_degree = pred_degree[mask]
                local_pred_feat = pred_neig_feat[mask]
                for local_positions, target_feat, target_missing in self._cached_targets:
                    pair_count = min(
                        local_positions.shape[0], target_feat.shape[0]
                    )
                    if pair_count == 0:
                        continue
                    aligned_pred_feat = local_pred_feat[
                        local_positions[:pair_count]
                    ]
                    aligned_pred_degree = local_pred_degree[
                        local_positions[:pair_count]
                    ]
                    loss_other = loss_other + greedy_loss(
                        aligned_pred_feat,
                        target_feat[:pair_count],
                        aligned_pred_degree,
                        target_missing[:pair_count],
                        max_pred=config["max_pred"],
                    )
                if self._cached_targets:
                    loss_other = loss_other / len(self._cached_targets)

                loss = (
                    config["num_missing_trade_off"] * loss_train_missing
                    + config["missing_feat_trade_off"] * loss_train_feat
                    + config["cls_trade_off"] * loss_train_label
                    + config.get(
                        "cross_client_feat_trade_off",
                        config["missing_feat_trade_off"],
                    )
                    * loss_other
                )

                return loss

            return custom_loss_fn
        else:
            def custom_loss_fn(embedding, logits, label, mask):
                loss = F.cross_entropy(logits[mask], label[mask])
                return loss

            return custom_loss_fn

    def execute(self):
        round_id = self.message_pool["round"]
        local_post_train_eval = (
            config.get("evaluation_protocol", "legacy")
            == "local_post_train_original"
        )

        if round_id < config["fedavg_pretrain_rounds"]:
            self.phase = -1
            self.task.model.phase = -1
            self._sync_model()
            self.task.loss_fn = self._get_standard_loss_fn()
            self.task.override_evaluate = (
                self._get_local_post_train_original_evaluate()
                if local_post_train_eval
                else None
            )
            self.task.train()

        elif round_id == config["fedavg_pretrain_rounds"]:
            self.phase = -1
            self.task.model.phase = -1
            self._sync_model()
            self._compute_embedding_statistics()
            # This is an administrative community-detection round and has no
            # local update.  The convergence runner excludes it from the
            # effective training-round axis.  Keeping the same read-only hook
            # here avoids falling back to a stale hook from the prior phase.
            self.task.override_evaluate = (
                self._get_local_post_train_original_evaluate()
                if local_post_train_eval
                else None
            )

        elif round_id < config["personalization_start_round"]:
            if not config.get("enable_generator", True):
                self.phase = -1
                self.task.model.phase = -1
                self._sync_community_model()
                self.task.loss_fn = self._get_standard_loss_fn()
                self.task.override_evaluate = (
                    self._get_local_post_train_original_evaluate()
                    if local_post_train_eval
                    else self._get_original_graph_override_evaluate(
                        personalized=False
                    )
                )
                self.task.train()
                return

            self.phase = 0
            self.task.model.phase = 0
            self._sync_community_model()
            self._precompute_cross_client_targets()
            self.task.loss_fn = self.get_custom_loss_fn()
            total_epochs = max(1, int(self.args.num_epochs))
            finetune_epochs = min(
                max(0, int(config.get("generator_classifier_finetune_epochs", 1))),
                max(total_epochs - 1, 0),
            )
            generator_epochs = total_epochs - finetune_epochs
            original_num_epochs = self.args.num_epochs
            try:
                self.args.num_epochs = generator_epochs
                self.task.train(self.splitted_impaired_data)

                # Spend the remaining local epoch budget on the graph used at
                # inference.  This prevents the classifier from being trained
                # only on an impaired graph and evaluated on a different one.
                if finetune_epochs > 0:
                    repaired_training_data = self.get_filled_subgraph()
                    self.task.model.phase = 1
                    self.task.loss_fn = self._get_standard_loss_fn()
                    self.args.num_epochs = finetune_epochs
                    self.task.train(repaired_training_data)
            finally:
                self.args.num_epochs = original_num_epochs
            self.task.override_evaluate = (
                self._get_local_post_train_original_evaluate()
                if local_post_train_eval
                else self._get_phase_0_override_evaluate()
            )
            self._release_generator_round_cache()

        else:
            generator_enabled = config.get("enable_generator", True)
            self.phase = 1 if generator_enabled else -1
            self.task.model.phase = self.phase
            # Load the final community generator before completing the graph.
            # The generated graph is fixed afterwards; personalized rounds
            # only update and synchronize classifier parameters.
            if generator_enabled and self.splitted_filled_data is None:
                self._sync_community_generator()
                self._sync_personalized_model()
                self.splitted_filled_data = self.get_filled_subgraph()
            else:
                self._sync_personalized_model()
            self.task.loss_fn = self.get_custom_loss_fn()
            self.prev_w = self.message_pool["server"].get("weight", None)
            if generator_enabled:
                self.task.override_evaluate = (
                    self._get_local_post_train_original_evaluate()
                    if local_post_train_eval
                    else self._get_phase_1_override_evaluate()
                )
                self.task.train(self.splitted_filled_data)
            else:
                self.task.override_evaluate = (
                    self._get_local_post_train_original_evaluate()
                    if local_post_train_eval
                    else self._get_original_graph_override_evaluate(
                        personalized=True
                    )
                )
                self.task.train()

    def _precompute_cross_client_targets(self):
        my_community = self.message_pool["server"].get(
            "client_to_community", {}
        ).get(self.client_id, -1)

        self._cached_community_clients = []
        self._cached_targets = []

        impaired_train_mask = self.splitted_impaired_data["train_mask"]
        local_train_labels = self.splitted_impaired_data["data"].y[
            impaired_train_mask
        ].detach().cpu()
        train_count = int(local_train_labels.numel())

        for client_id in self.message_pool["sampled_clients"]:
            if client_id == self.client_id:
                continue
            other_community = self.message_pool["server"].get(
                "client_to_community", {}
            ).get(client_id, -1)
            if other_community != my_community:
                continue

            other_message = self.message_pool[f"client_{client_id}"]
            other_feat = other_message["feat"]
            other_neighbors = other_message["original_neighbors"]
            other_labels = other_message.get("label")
            other_train_mask = other_message.get("train_mask")
            if other_labels is None or other_train_mask is None or train_count <= 0:
                continue

            other_labels = torch.as_tensor(other_labels).detach().cpu().reshape(-1)
            other_train_mask = torch.as_tensor(
                other_train_mask, dtype=torch.bool
            ).detach().cpu().reshape(-1)
            usable = min(other_labels.numel(), other_train_mask.numel(), other_feat.shape[0])
            other_labels = other_labels[:usable]
            other_train_mask = other_train_mask[:usable]

            # Align every remote central node with the class of the local
            # prediction it supervises.  Missing classes are skipped instead
            # of falling back to an unrelated random node.
            aligned_pairs = []
            for local_position, class_label in enumerate(local_train_labels.tolist()):
                candidates = torch.nonzero(
                    other_train_mask & (other_labels == int(class_label)),
                    as_tuple=False,
                ).reshape(-1)
                if candidates.numel() == 0:
                    continue
                selected = int(
                    candidates[np.random.randint(0, candidates.numel())].item()
                )
                aligned_pairs.append((local_position, selected))

            if not aligned_pairs:
                continue

            self._cached_community_clients.append(client_id)
            global_target_feat_list = []
            target_num_missing_list = []
            local_position_list = []

            for local_position, node_id in aligned_pairs:
                other_neighbor_list = other_neighbors.get(node_id, set())
                valid_neighbors = [
                    n for n in other_neighbor_list if n < other_feat.shape[0]
                ][: config["max_pred"]]

                n_valid = len(valid_neighbors)
                if n_valid == 0:
                    feat_pad = torch.zeros(
                        config["max_pred"],
                        self.task.num_feats,
                        dtype=self.task.data.x.dtype,
                        device=self.device,
                    )
                    global_target_feat_list.append(feat_pad)
                    target_num_missing_list.append(0.0)
                    local_position_list.append(local_position)
                else:
                    # Index all neighbor rows together so the feature axis is
                    # preserved.  Indexing one row at a time produces [F]
                    # tensors, which cannot be concatenated with a [K, F]
                    # padding tensor and would flatten the supervision target
                    # even when no padding is required.
                    neighbor_feat = other_feat[valid_neighbors].to(
                        device=self.device,
                        dtype=self.task.data.x.dtype,
                    )
                    if neighbor_feat.dim() == 1:
                        neighbor_feat = neighbor_feat.unsqueeze(0)
                    if (
                        neighbor_feat.dim() != 2
                        or neighbor_feat.shape[1] != self.task.num_feats
                    ):
                        raise ValueError(
                            "Cross-client neighbor features must have shape "
                            f"[N, {self.task.num_feats}], got "
                            f"{tuple(neighbor_feat.shape)} from client "
                            f"{client_id}."
                        )

                    feat_stacked = torch.zeros(
                        config["max_pred"],
                        self.task.num_feats,
                        dtype=neighbor_feat.dtype,
                        device=self.device,
                    )
                    feat_stacked[:n_valid] = neighbor_feat[:n_valid]
                    global_target_feat_list.append(feat_stacked)
                    target_num_missing_list.append(float(n_valid))
                    local_position_list.append(local_position)

            if len(global_target_feat_list) > 0:
                target_feat_tensor = torch.stack(global_target_feat_list, dim=0)
                target_missing_tensor = torch.tensor(
                    target_num_missing_list, dtype=torch.float, device=self.device
                )
                local_positions = torch.tensor(
                    local_position_list, dtype=torch.long, device=self.device
                )
                self._cached_targets.append(
                    (local_positions, target_feat_tensor, target_missing_tensor)
                )

    def _release_generator_round_cache(self):
        """Release phase-0 tensors that are not needed after local training."""
        self._cached_targets = []
        self._cached_community_clients = []

        # LocSAGEPlus stores the most recent generator outputs as attributes.
        # Keeping them for every simulated client retains unnecessary GPU
        # tensors until the next round, even though evaluation uses phase 1.
        self.task.model.output_pred_degree = None
        self.task.model.output_pred_neig_feat = None
        self.task.model.output_mend_graph = None

    def _get_standard_loss_fn(self):
        def standard_loss_fn(embedding, logits, label, mask):
            return F.cross_entropy(logits[mask], label[mask])

        return standard_loss_fn

    def _coerce_bool_mask(self, mask, num_nodes, device):
        """Convert a split mask (bool tensor, 1-D long index tensor, or python
        list) to a boolean mask of length ``num_nodes`` on ``device``.

        Used by the override_evaluate functions so the trainer is free to pass
        either the original server-style boolean masks or client-local index
        tensors when evaluating on an arbitrary ``splitted_data`` graph (e.g.
        global graph from the trainer or local filled subgraph from client).
        """
        if mask is None:
            return torch.zeros(num_nodes, dtype=torch.bool, device=device)
        if torch.is_tensor(mask):
            t = mask.detach().to(device)
        else:
            t = torch.as_tensor(mask, device=device)
        if t.dtype == torch.bool:
            if t.ndim == 0:
                # Degenerate scalar bool; treat as all False.
                out = torch.zeros(num_nodes, dtype=torch.bool, device=device)
                if t.item():
                    out[:num_nodes] = True
                return out
            if t.numel() == num_nodes:
                return t.reshape(num_nodes).to(torch.bool)
            # Shape mismatch: treat as integer index tensor.
            t = t.reshape(-1)
        else:
            t = t.to(torch.long).reshape(-1)
        out = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        if t.numel() == 0:
            return out
        valid = (t >= 0) & (t < num_nodes)
        if not valid.all():
            t = t[valid]
        if t.numel() > 0:
            out.scatter_(0, t, True)
        return out

    def _apply_override_evaluate(self, splitted_data, mute, force_phase):
        """Shared body for phase-0 and phase-1 override evaluate.

        When ``splitted_data`` is provided by the trainer (e.g. the server's
        global split for ``local_model_on_global_data`` mode) we must use its
        masks verbatim and *not* fall back to client-local masks. Otherwise
        trainer early-stop sees a discontinuous val metric after Phase 0 and
        locks best_round at the last FedAvg warm-up round.
        """
        if splitted_data is None:
            raise ValueError("splitted_data must be resolved before calling _apply_override_evaluate")

        graph = splitted_data["data"]
        # Ensure the graph sits on the model device so masks + logits align.
        model_device = next(self.task.model.parameters()).device
        try:
            graph_num_nodes = graph.num_nodes
        except Exception:
            graph_num_nodes = int(graph.x.shape[0])
        # Graph to device if misaligned (cheap copy; shared embeddings avoid duplication).
        try:
            graph_on_device = graph.to(model_device)
        except Exception:
            graph_on_device = graph
        if hasattr(graph_on_device, "y") and graph_on_device.y is not None:
            try:
                labels = graph_on_device.y.to(model_device)
            except Exception:
                labels = graph_on_device.y
        else:
            labels = None

        train_mask = self._coerce_bool_mask(splitted_data.get("train_mask"), graph_num_nodes, model_device)
        val_mask = self._coerce_bool_mask(splitted_data.get("val_mask"), graph_num_nodes, model_device)
        test_mask = self._coerce_bool_mask(splitted_data.get("test_mask"), graph_num_nodes, model_device)
        del splitted_data  # release reference early

        original_phase = self.task.model.phase
        was_training = self.task.model.training
        if force_phase is not None:
            self.task.model.phase = force_phase
        self.task.model.eval()
        try:
            with torch.no_grad():
                embedding, logits = self.task.model.forward(graph_on_device)
                # In generator mode the forward pass appends synthetic nodes.
                # Split masks and labels describe only the input/original
                # nodes, so generated nodes must participate in message
                # passing without being selected by supervised metrics.
                embedding = embedding[:graph_num_nodes]
                logits = logits[:graph_num_nodes]
                if labels is None:
                    labels = graph_on_device.y
                if labels is not None and labels.device != logits.device:
                    labels = labels.to(logits.device)

                def _xe(mask):
                    if mask is None or not mask.any():
                        return torch.tensor(0.0, device=logits.device)
                    y_logits = logits[mask]
                    y_true = labels[mask]
                    return F.cross_entropy(y_logits, y_true)

                loss_train = _xe(train_mask)
                loss_val = _xe(val_mask)
                loss_test = _xe(test_mask)

            eval_output = {
                "embedding": embedding,
                "logits": logits,
                "loss_train": loss_train,
                "loss_val": loss_val,
                "loss_test": loss_test,
            }

            metric_train = compute_supervised_metrics(
                metrics=self.args.metrics,
                logits=logits[train_mask],
                labels=labels[train_mask],
                suffix="train",
            ) if train_mask.any() else {f"{m}_train": 0.0 for m in self.args.metrics}

            metric_val = compute_supervised_metrics(
                metrics=self.args.metrics,
                logits=logits[val_mask],
                labels=labels[val_mask],
                suffix="val",
            ) if val_mask.any() else {f"{m}_val": 0.0 for m in self.args.metrics}

            metric_test = compute_supervised_metrics(
                metrics=self.args.metrics,
                logits=logits[test_mask],
                labels=labels[test_mask],
                suffix="test",
            ) if test_mask.any() else {f"{m}_test": 0.0 for m in self.args.metrics}

            eval_output = {**eval_output, **metric_train, **metric_val, **metric_test}
            if not mute:
                info = ""
                for key, val in eval_output.items():
                    try:
                        info += f"\t{key}: {val:.4f}"
                    except Exception:
                        continue
                prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
                print(prefix + info)
        finally:
            self.task.model.phase = original_phase
            if was_training:
                self.task.model.train()
        return eval_output

    def _get_phase_0_override_evaluate(self):
        def override_evaluate(splitted_data=None, mute=False):
            # server.execute() has already aggregated the current classifier
            # globally and NeighGen within each community.  Evaluate that
            # current aggregate on a freshly repaired version of the same
            # graph/masks used for validation.
            self._sync_community_model()
            if splitted_data is None:
                splitted_data = {
                    "data": self.task.data,
                    "train_mask": self.task.train_mask,
                    "val_mask": self.task.val_mask,
                    "test_mask": self.task.test_mask,
                }
            repaired_data = self.get_filled_subgraph(splitted_data)
            return self._apply_override_evaluate(
                repaired_data, mute=mute, force_phase=1
            )

        return override_evaluate

    def _get_local_post_train_original_evaluate(self):
        """Evaluate the in-memory post-local-update model on an unchanged graph.

        The generic trainer evaluates after ``server.execute()``, but server
        aggregation does not mutate client models.  Deliberately avoiding all
        ``_sync_*`` calls here therefore measures the same parameter state in
        every training phase: the client model after its current local update
        and before the current aggregate is downloaded next round.
        """
        def override_evaluate(splitted_data=None, mute=False):
            if splitted_data is None:
                splitted_data = {
                    "data": self.task.data,
                    "train_mask": self.task.train_mask,
                    "val_mask": self.task.val_mask,
                    "test_mask": self.task.test_mask,
                }
            # Any phase other than zero bypasses NeighGen in LocSAGEPlus.
            # Using -1 documents that this metric is classifier-only and
            # keeps the evaluation graph unchanged across all phases.
            return self._apply_override_evaluate(
                splitted_data, mute=mute, force_phase=-1
            )

        return override_evaluate

    def _get_phase_1_override_evaluate(self):
        def override_evaluate(splitted_data=None, mute=False):
            # server.execute() has already produced the current round's
            # personalized aggregate.  Load it before evaluating so the
            # metric measures aggregation, not the pre-aggregation local SGD
            # model that happened to remain in client memory.
            self._sync_personalized_model()
            if splitted_data is None:
                splitted_data = self.splitted_filled_data
            elif splitted_data.get("data") is self.task.data:
                splitted_data = self.splitted_filled_data
            else:
                graph = splitted_data["data"]
                cache_key = (
                    id(graph),
                    int(graph.x.shape[0]),
                    int(graph.edge_index.shape[1]),
                )
                if cache_key not in self._external_filled_data_cache:
                    self._external_filled_data_cache[cache_key] = (
                        self.get_filled_subgraph(splitted_data)
                    )
                splitted_data = self._external_filled_data_cache[cache_key]
            return self._apply_override_evaluate(splitted_data, mute=mute, force_phase=None)

        return override_evaluate

    def _get_original_graph_override_evaluate(self, personalized):
        """Evaluate the current aggregate on unchanged client/global graphs."""
        def override_evaluate(splitted_data=None, mute=False):
            if personalized:
                self._sync_personalized_model()
            else:
                self._sync_community_model()
            if splitted_data is None:
                splitted_data = {
                    "data": self.task.data,
                    "train_mask": self.task.train_mask,
                    "val_mask": self.task.val_mask,
                    "test_mask": self.task.test_mask,
                }
            return self._apply_override_evaluate(
                splitted_data, mute=mute, force_phase=-1
            )

        return override_evaluate

    def _sync_model(self):
        with torch.no_grad():
            for local_param, global_param in zip(
                self.task.model.parameters(),
                self.message_pool["server"]["weight"],
            ):
                local_param.data.copy_(global_param)

    def _load_partial_state(self, partial_state):
        if not partial_state:
            return
        model_state = self.task.model.state_dict()
        for name, value in partial_state.items():
            if name in model_state:
                model_state[name] = value
        self.task.model.load_state_dict(model_state)

    def _sync_community_generator(self):
        server_message = self.message_pool["server"]
        community_id = server_message.get("client_to_community", {}).get(
            self.client_id, -1
        )
        community_generators = server_message.get(
            "community_generator_weights", {}
        )
        generator_weight = community_generators.get(
            community_id,
            server_message.get("generator_weight"),
        )
        self._load_partial_state(generator_weight)

    def _sync_community_model(self):
        self._sync_community_generator()
        self._load_partial_state(
            self.message_pool["server"].get("classifier_weight")
        )

    def _sync_personalized_model(self):
        if f"personalized_{self.client_id}" in self.message_pool["server"]:
            weight = self.message_pool["server"][f"personalized_{self.client_id}"]
        else:
            weight = self.message_pool["server"]["weight"]

        if isinstance(weight, dict):
            # Personalized/global weights in phase 4 contain classifier keys
            # only, so the local community generator remains unchanged.
            self._load_partial_state(weight)
        else:
            with torch.no_grad():
                for local_param, global_param in zip(
                    self.task.model.parameters(), weight
                ):
                    local_param.data.copy_(global_param)

    def _compute_embedding_statistics(self):
        self.task.model.eval()
        with torch.no_grad():
            data = self.task.data
            embedding, _ = self.task.model.classifier(data)

            class_mean_embedding = {}
            class_node_count = {}
            train_mask = self.task.train_mask
            labels = data.y.to(self.device)
            embedding_dim = embedding.shape[1]

            for class_i in range(self.task.num_global_classes):
                selected = train_mask & (labels == class_i)
                count = int(selected.sum().item())
                class_node_count[class_i] = count
                if count == 0:
                    class_mean_embedding[class_i] = torch.zeros(
                        embedding_dim, device=self.device
                    )
                else:
                    class_mean_embedding[class_i] = (
                        embedding[selected].mean(dim=0).detach().clone()
                    )

            self.class_mean_embedding = class_mean_embedding
            self.class_node_count = class_node_count

            count = int(train_mask.sum().item())
            if count == 0:
                self.client_mean_embedding = torch.zeros(
                    embedding_dim, device=self.device
                )
                self.client_embedding_variance = torch.zeros(
                    embedding_dim, device=self.device
                )
            else:
                self.client_mean_embedding = (
                    embedding[train_mask].mean(dim=0).detach().clone()
                )
                self.client_embedding_variance = embedding[
                    train_mask
                ].var(dim=0, unbiased=False).detach().clone()

            self.client_node_count = count

            num_nodes = data.x.shape[0]
            num_bins = config.get("community_degree_hist_bins", 8)
            edge_index = data.edge_index
            degree = torch.zeros(num_nodes, dtype=torch.float, device=self.device)
            if edge_index.shape[1] > 0:
                target = edge_index[1]
                degree.index_add_(
                    0,
                    target,
                    torch.ones(target.shape[0], device=self.device),
                )
            degree_bins = torch.floor(torch.log2(degree + 1.0)).long()
            degree_bins = degree_bins.clamp(max=num_bins - 1)
            histogram = torch.bincount(degree_bins, minlength=num_bins).float()
            self.degree_histogram = histogram / histogram.sum().clamp_min(1.0)

        self.task.model.train()

    @torch.no_grad()
    def get_functional_embedding(self):
        self.task.model.eval()
        with torch.no_grad():
            proxy_in = self.message_pool["server"].get("proxy", None)
            if proxy_in is None:
                return np.zeros(self.args.hid_dim)
            proxy_in = proxy_in.to(self.device)
            proxy_out, _ = self.task.model(proxy_in)
            proxy_out = proxy_out.mean(dim=0)
            return proxy_out.clone().detach().cpu().numpy()

    @torch.no_grad()
    def get_community_functional_embedding(self):
        self.task.model.eval()
        with torch.no_grad():
            community_id = self.message_pool["server"].get(
                "client_to_community", {}
            ).get(self.client_id, -1)
            proxy_key = f"community_proxy_{community_id}"
            if proxy_key in self.message_pool["server"]:
                proxy_in = self.message_pool["server"][proxy_key]
            else:
                proxy_in = self.message_pool["server"].get("proxy", None)
            if proxy_in is None:
                return np.zeros(self.args.hid_dim)
            proxy_in = proxy_in.to(self.device)
            proxy_out, _ = self.task.model(proxy_in)
            proxy_out = proxy_out.mean(dim=0)
            return proxy_out.clone().detach().cpu().numpy()

    def send_message(self):
        round_id = self.message_pool["round"]

        if round_id < config["fedavg_pretrain_rounds"]:
            self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters()),
                "feat": self.task.data.x,
                "original_neighbors": self.original_neighbors,
                "label": self.task.data.y.detach().cpu(),
                "train_mask": self.task.train_mask.detach().cpu(),
            }

        elif round_id == config["fedavg_pretrain_rounds"]:
            self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "class_mean_embedding": self.class_mean_embedding,
                "class_node_count": self.class_node_count,
                "client_mean_embedding": self.client_mean_embedding,
                "client_embedding_variance": self.client_embedding_variance,
                "degree_histogram": self.degree_histogram,
                "client_node_count": self.client_node_count,
                "feat": self.task.data.x,
                "original_neighbors": self.original_neighbors,
                "label": self.task.data.y.detach().cpu(),
                "train_mask": self.task.train_mask.detach().cpu(),
            }

        elif round_id < config["personalization_start_round"]:
            message = {
                "num_samples": self.task.num_samples,
                "weight": {
                    # Communication snapshots do not need to remain on GPU.
                    # CPU copies avoid retaining a second full fGen decoder
                    # for every simulated client until server aggregation.
                    name: value.detach().cpu().clone()
                    for name, value in self.task.model.state_dict().items()
                },
                "feat": self.task.data.x,
                "original_neighbors": self.original_neighbors,
                "label": self.task.data.y.detach().cpu(),
                "train_mask": self.task.train_mask.detach().cpu(),
            }
            self.message_pool[f"client_{self.client_id}"] = message

        else:
            message = {
                "num_samples": self.task.num_samples,
                "weight": {
                    name: value.detach().cpu().clone()
                    for name, value in self.task.model.state_dict().items()
                    if name.startswith("classifier.")
                },
                "feat": self.task.data.x,
                "original_neighbors": self.original_neighbors,
            }
            if config.get("enable_personalized_aggregation", True):
                message["functional_embedding"] = self.get_functional_embedding()
            if (
                config.get("enable_personalized_aggregation", True)
                and config.get("similarity_method") == "community_proxy"
            ):
                message["community_functional_embedding"] = (
                    self.get_community_functional_embedding()
                )
            self.message_pool[f"client_{self.client_id}"] = message
