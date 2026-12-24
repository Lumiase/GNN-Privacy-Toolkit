import torch
import numpy as np
from openfgl.flcore.base import BaseServer
from openfgl.flcore.fedcgp.fedcgp_config import config
from openfgl.flcore.fedcgp.community_clustering import adaptive_average_linkage
from openfgl.flcore.fedcgp.similarity import (
    compute_similarity_matrix,
    generate_community_proxies,
)
from openfgl.flcore.fedsage_plus.locsage_plus import LocSAGEPlus


class FedCGPServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedCGPServer, self).__init__(
            args, global_data, data_dir, message_pool, device, personalized=True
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

        self.global_class_mean_embedding = {}
        self.global_client_mean_embedding = None
        self.global_variance = None
        self.embedding_statistics_initialized = False
        self.client_similarity_matrix = None
        self.client_similarity_scores = {}
        self.client_multiview_descriptors = {}
        self.community_clustering_diagnostics = {}
        self.client_communities = {}
        self.client_to_community = {}
        self.community_prototypes = {}
        self.community_proxies = {}
        self.generator_weight = {}
        self.community_generator_weights = {}
        # Personalized weights are keyed by the real client ID.  Besides
        # providing a clean first-round fallback, this avoids assigning a
        # previous round's positional weight to a different sampled client.
        self.update_weights = {}

    def execute(self):
        round_id = self.message_pool["round"]

        if round_id < config["fedavg_pretrain_rounds"]:
            self._phase0_fedavg()
        elif round_id == config["fedavg_pretrain_rounds"]:
            self._phase1_community_detection()
        elif round_id < config["personalization_start_round"]:
            if config.get("enable_generator", True):
                self._phase2_generator_training()
            else:
                self._phase2_classifier_fedavg()
        else:
            if config.get("enable_personalized_aggregation", True):
                self._phase3_personalized_aggregation()
            else:
                self._phase3_classifier_fedavg()

    def _phase0_fedavg(self):
        with torch.no_grad():
            num_tot_samples = sum(
                [
                    self.message_pool[f"client_{client_id}"]["num_samples"]
                    for client_id in self.message_pool["sampled_clients"]
                ]
            )
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = (
                    self.message_pool[f"client_{client_id}"]["num_samples"]
                    / num_tot_samples
                )
                for local_param, global_param in zip(
                    self.message_pool[f"client_{client_id}"]["weight"],
                    self.task.model.parameters(),
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def _phase1_community_detection(self):
        self._aggregate_embedding_statistics()
        self._run_community_detection()
        self._build_community_prototypes()
        self._initialize_community_generators()

        if config.get("similarity_method") == "community_proxy":
            self.community_proxies = generate_community_proxies(self)

        print(
            f"[FedCGP] Community detection complete: "
            f"{len(self.client_communities)} communities, "
            f"assignments: {self.client_to_community}"
        )

    def _aggregate_embedding_statistics(self):
        sampled_clients = self.message_pool["sampled_clients"]
        total_count = 0
        weighted_class_sum = {}
        weighted_sem_sum = None
        weighted_variance = None

        for client_id in sampled_clients:
            message = self.message_pool[f"client_{client_id}"]
            count = int(message["client_node_count"])
            total_count += count

            for class_i in range(self.task.num_global_classes):
                class_count = message["class_node_count"][class_i]
                if class_count > 0:
                    if class_i not in weighted_class_sum:
                        weighted_class_sum[class_i] = count * message[
                            "class_mean_embedding"
                        ][class_i]
                    else:
                        weighted_class_sum[class_i] += (
                            count
                            * message["class_mean_embedding"][class_i]
                        )

            if count > 0:
                if weighted_sem_sum is None:
                    weighted_sem_sum = count * message["client_mean_embedding"]
                else:
                    weighted_sem_sum = (
                        weighted_sem_sum
                        + count * message["client_mean_embedding"]
                    )

                if weighted_variance is None:
                    weighted_variance = count * message["client_embedding_variance"]
                else:
                    weighted_variance = (
                        weighted_variance
                        + count * message["client_embedding_variance"]
                    )

        for class_i in range(self.task.num_global_classes):
            if class_i in weighted_class_sum and total_count > 0:
                self.global_class_mean_embedding[class_i] = (
                    weighted_class_sum[class_i] / total_count
                )

        if total_count > 0:
            self.global_client_mean_embedding = weighted_sem_sum / total_count
        else:
            self.global_client_mean_embedding = None

        self.global_variance = (
            weighted_variance / max(total_count, 1)
            if weighted_variance is not None
            else None
        )
        self.embedding_statistics_initialized = True

    def _run_community_detection(self):
        sampled_clients = sorted(self.message_pool["sampled_clients"])
        expected_clients = list(range(self.args.num_clients))
        if sampled_clients != expected_clients:
            raise RuntimeError(
                "FedCGP one-time community detection requires all clients "
                "to participate in the detection round. Set client_frac=1.0 "
                "or add a multi-round statistics collection stage."
            )

        if not config.get("enable_community_detection", True):
            # Neutral community structure: one global group.  This preserves
            # the input graph partition and the phase schedule while removing
            # both community-specific generator aggregation and the relative
            # same-community bonus used by personalized aggregation.
            self.client_communities = {0: tuple(sampled_clients)}
            self.client_to_community = {
                client_id: 0 for client_id in sampled_clients
            }
            self.client_similarity_matrix = torch.full(
                (self.args.num_clients, self.args.num_clients),
                0.5,
                device=self.device,
            )
            self.client_similarity_scores = {}
            self.client_multiview_descriptors = {}
            self.community_clustering_diagnostics = {
                "disabled": True,
                "strategy": "single_global_community",
                "selected_k": 1,
            }
            return

        self._prepare_multiview_descriptors()
        self._compute_client_similarity_scores()

        (
            self.client_communities,
            self.community_clustering_diagnostics,
        ) = adaptive_average_linkage(
            similarity_matrix=self.client_similarity_matrix,
            client_ids=sampled_clients,
            min_communities=config["community_min_communities"],
            max_communities=config["community_max_communities"],
            min_silhouette=config["community_min_silhouette"],
            min_similarity_gap=config["community_min_similarity_gap"],
            singleton_penalty=config["community_singleton_penalty"],
            gap_weight=config["community_gap_weight"],
            forced_num_communities=config["community_forced_num_communities"],
            allow_singleton=config["community_allow_singleton"],
            max_community_size=config["community_max_size"],
            size_balance_weight=config["community_size_balance_weight"],
        )

        self.client_to_community = {}
        for community_id, members in self.client_communities.items():
            for client_id in members:
                self.client_to_community[client_id] = community_id

        self._check_and_degrade_communities()

    def _check_and_degrade_communities(self):
        assigned_clients = [
            client_id
            for members in self.client_communities.values()
            for client_id in members
        ]
        expected_clients = list(range(self.args.num_clients))
        if sorted(assigned_clients) != expected_clients:
            raise RuntimeError(
                "Community detection must assign every client exactly once"
            )
        if len(set(assigned_clients)) != len(assigned_clients):
            raise RuntimeError("A client was assigned to multiple communities")
        if any(len(members) == 0 for members in self.client_communities.values()):
            raise RuntimeError("Community detection produced an empty community")

    def _prepare_multiview_descriptors(self):
        sampled_clients = sorted(self.message_pool["sampled_clients"])
        total_count = 0
        weighted_variance = None
        for client_id in sampled_clients:
            message = self.message_pool[f"client_{client_id}"]
            count = int(message["client_node_count"])
            variance = message["client_embedding_variance"]
            total_count += count
            if weighted_variance is None:
                weighted_variance = count * variance
            else:
                weighted_variance += count * variance
        global_variance = weighted_variance / max(total_count, 1)

        self.client_multiview_descriptors = {}
        for client_id in sampled_clients:
            message = self.message_pool[f"client_{client_id}"]
            class_counts = torch.tensor(
                [
                    message["class_node_count"][class_i]
                    for class_i in range(self.task.num_global_classes)
                ],
                dtype=torch.float,
                device=self.device,
            )
            label_distribution = class_counts / class_counts.sum().clamp_min(1.0)
            degree_distribution = message["degree_histogram"].to(self.device)
            degree_distribution = degree_distribution / degree_distribution.sum().clamp_min(1.0)

            self.client_multiview_descriptors[client_id] = {
                "semantic_residual": (
                    message["client_mean_embedding"]
                    - self.global_client_mean_embedding
                ),
                "embedding_variance_residual": (
                    message["client_embedding_variance"] - global_variance
                ),
                "label_distribution": label_distribution,
                "degree_distribution": degree_distribution,
            }

    def _compute_client_similarity_scores(self):
        sampled_clients = sorted(self.message_pool["sampled_clients"])
        num_clients = self.args.num_clients
        self.client_similarity_matrix = torch.eye(num_clients, device=self.device)
        self.client_similarity_scores = {}

        for idx_i, client_i in enumerate(sampled_clients):
            for client_j in sampled_clients[idx_i + 1 :]:
                score = self._compute_pairwise_similarity(client_i, client_j)
                final_similarity = score["final_similarity"]
                self.client_similarity_scores[(client_i, client_j)] = score
                self.client_similarity_scores[(client_j, client_i)] = score
                self.client_similarity_matrix[client_i, client_j] = final_similarity
                self.client_similarity_matrix[client_j, client_i] = final_similarity

    def _compute_pairwise_similarity(self, client_i, client_j):
        import torch.nn.functional as F

        message_i = self.message_pool[f"client_{client_i}"]
        message_j = self.message_pool[f"client_{client_j}"]
        descriptor_i = self.client_multiview_descriptors[client_i]
        descriptor_j = self.client_multiview_descriptors[client_j]

        w = config["community_view_weights"]

        sim_label = F.cosine_similarity(
            descriptor_i["label_distribution"].unsqueeze(0),
            descriptor_j["label_distribution"].unsqueeze(0),
        ).item()
        sim_label = (sim_label + 1) / 2

        sim_degree = F.cosine_similarity(
            descriptor_i["degree_distribution"].unsqueeze(0),
            descriptor_j["degree_distribution"].unsqueeze(0),
        ).item()
        sim_degree = (sim_degree + 1) / 2

        sim_semantic = F.cosine_similarity(
            descriptor_i["semantic_residual"].unsqueeze(0),
            descriptor_j["semantic_residual"].unsqueeze(0),
        ).item()
        sim_semantic = (sim_semantic + 1) / 2

        sim_variance = F.cosine_similarity(
            descriptor_i["embedding_variance_residual"].unsqueeze(0),
            descriptor_j["embedding_variance_residual"].unsqueeze(0),
        ).item()
        sim_variance = (sim_variance + 1) / 2

        class_sims = []
        for class_i in range(self.task.num_global_classes):
            count_i = message_i["class_node_count"][class_i]
            count_j = message_j["class_node_count"][class_i]
            if count_i > 0 and count_j > 0:
                proto_i = message_i["class_mean_embedding"][class_i]
                proto_j = message_j["class_mean_embedding"][class_i]
                sim = F.cosine_similarity(proto_i.unsqueeze(0), proto_j.unsqueeze(0)).item()
                class_sims.append((sim + 1) / 2)

        sim_class = sum(class_sims) / len(class_sims) if class_sims else 0.5

        final_similarity = (
            w["class_residual"] * sim_class
            + w["semantic_residual"] * sim_semantic
            + w["label_distribution"] * sim_label
            + w["degree_distribution"] * sim_degree
            + w["embedding_variance"] * sim_variance
        )

        return {
            "final_similarity": final_similarity,
            "class_similarity": sim_class,
            "semantic_similarity": sim_semantic,
            "label_similarity": sim_label,
            "degree_similarity": sim_degree,
            "variance_similarity": sim_variance,
        }

    def _build_community_prototypes(self):
        self.community_prototypes = {}
        for community_id, members in self.client_communities.items():
            sem_sum = None
            sem_count = 0
            class_sum = {}
            class_count = {}

            for client_id in members:
                client_message = self.message_pool[f"client_{client_id}"]
                client_count = client_message["client_node_count"]
                if client_count > 0:
                    sem_proto = client_message["client_mean_embedding"]
                    sem_count += client_count
                    sem_sum = (
                        client_count * sem_proto
                        if sem_sum is None
                        else sem_sum + client_count * sem_proto
                    )

                for class_i in range(self.task.num_global_classes):
                    count = client_message["class_node_count"][class_i]
                    if class_i not in class_count:
                        class_count[class_i] = 0
                    if count == 0:
                        continue
                    proto = client_message["class_mean_embedding"][class_i]
                    class_count[class_i] += count
                    if class_i not in class_sum:
                        class_sum[class_i] = count * proto
                    else:
                        class_sum[class_i] += count * proto

            if sem_count == 0:
                sem = torch.zeros_like(
                    next(iter(self.global_class_mean_embedding.values()))
                )
            else:
                sem = sem_sum / sem_count

            class_proto = []
            class_mask = []
            for class_i in range(self.task.num_global_classes):
                if class_count.get(class_i, 0) == 0:
                    class_proto.append(torch.zeros_like(sem))
                    class_mask.append(0.0)
                else:
                    class_proto.append(class_sum[class_i] / class_count[class_i])
                    class_mask.append(1.0)

            self.community_prototypes[community_id] = {
                "sem": sem.detach().clone(),
                "class": torch.stack(class_proto, dim=0).detach().clone(),
                "mask": torch.tensor(class_mask, device=self.device),
            }

    def _state_with_prefix(self, prefix, state=None, clone=True):
        source = self.task.model.state_dict() if state is None else state
        selected = {}
        for name, value in source.items():
            if not name.startswith(prefix):
                continue
            value = value.detach()
            selected[name] = value.clone() if clone else value
        return selected

    def _load_partial_state(self, partial_state):
        if not partial_state:
            return
        model_state = self.task.model.state_dict()
        for name, value in partial_state.items():
            if name in model_state:
                model_state[name] = value
        self.task.model.load_state_dict(model_state)

    def _initialize_community_generators(self):
        # Generator parameters contain a very large feature-decoder matrix.
        # Keep persistent server copies on CPU; load_state_dict copies them to
        # a client's device when that client starts its local round.
        self.generator_weight = {
            name: value.cpu()
            for name, value in self._state_with_prefix("neighGen.").items()
        }
        self.community_generator_weights = {
            community_id: {
                name: value.detach().clone()
                for name, value in self.generator_weight.items()
            }
            for community_id in self.client_communities
        }

    def _phase2_generator_training(self):
        sampled_clients = self.message_pool["sampled_clients"]

        # The classifier remains a globally shared component during generator
        # training so every community learns in the same label space.
        total_samples = sum(
            self.message_pool[f"client_{client_id}"]["num_samples"]
            for client_id in sampled_clients
        )
        classifier_ratios = [
            self.message_pool[f"client_{client_id}"]["num_samples"]
            / total_samples
            for client_id in sampled_clients
        ]
        classifier_states = [
            self._state_with_prefix(
                "classifier.",
                self.message_pool[f"client_{client_id}"]["weight"],
                clone=False,
            )
            for client_id in sampled_clients
        ]
        self._load_partial_state(
            self.aggregate(classifier_states, classifier_ratios)
        )

        # NeighGen is aggregated independently inside each community.  A
        # singleton community naturally keeps its sole client's generator.
        for community_id, members in self.client_communities.items():
            participants = [
                client_id for client_id in sampled_clients if client_id in members
            ]
            if not participants:
                continue
            community_samples = sum(
                self.message_pool[f"client_{client_id}"]["num_samples"]
                for client_id in participants
            )
            community_ratios = [
                self.message_pool[f"client_{client_id}"]["num_samples"]
                / community_samples
                for client_id in participants
            ]
            generator_states = [
                self._state_with_prefix(
                    "neighGen.",
                    self.message_pool[f"client_{client_id}"]["weight"],
                    clone=False,
                )
                for client_id in participants
            ]
            self.community_generator_weights[community_id] = self.aggregate(
                generator_states,
                community_ratios,
            )

        # Make the just-aggregated phase-2 state visible to the evaluation
        # hook in this same round.  Without this, validation measures each
        # client's pre-aggregation local state.
        current_server_message = self.message_pool.setdefault("server", {})
        current_server_message["classifier_weight"] = self._state_with_prefix(
            "classifier."
        )
        current_server_message["community_generator_weights"] = (
            self.community_generator_weights
        )
        current_server_message["generator_weight"] = self.generator_weight
        current_server_message["client_to_community"] = self.client_to_community
        current_server_message["generator_aggregation_round"] = (
            self.message_pool["round"]
        )

    def _aggregate_sampled_classifiers(self):
        sampled_clients = self.message_pool["sampled_clients"]
        total_samples = sum(
            self.message_pool[f"client_{client_id}"]["num_samples"]
            for client_id in sampled_clients
        )
        if total_samples <= 0:
            raise RuntimeError("Cannot aggregate classifiers with zero samples")
        ratios = [
            self.message_pool[f"client_{client_id}"]["num_samples"]
            / total_samples
            for client_id in sampled_clients
        ]
        classifier_states = [
            self._state_with_prefix(
                "classifier.",
                self.message_pool[f"client_{client_id}"]["weight"],
                clone=False,
            )
            for client_id in sampled_clients
        ]
        self._load_partial_state(self.aggregate(classifier_states, ratios))

    def _phase2_classifier_fedavg(self):
        """Generator ablation: train/aggregate classifiers on original graphs."""
        self._aggregate_sampled_classifiers()
        current_server_message = self.message_pool.setdefault("server", {})
        current_server_message["classifier_weight"] = self._state_with_prefix(
            "classifier."
        )
        current_server_message["classifier_aggregation_round"] = (
            self.message_pool["round"]
        )

    def _phase3_classifier_fedavg(self):
        """Personalization ablation: retain the global FedAvg classifier."""
        self._aggregate_sampled_classifiers()
        self.update_weights = {}
        current_server_message = self.message_pool.setdefault("server", {})
        current_server_message["weight"] = self._state_with_prefix(
            "classifier."
        )
        current_server_message["global_aggregation_round"] = (
            self.message_pool["round"]
        )

    def _phase3_personalized_aggregation(self):
        # sim_matrix is already a row-stochastic weight matrix produced by
        # the soft-community reward softmax (cross-community clients retain
        # a small but non-zero contribution proportional to similarity).
        sim_matrix, local_weights = compute_similarity_matrix(self)

        ratio = (
            np.array(
                [
                    self.message_pool[f"client_{i}"]["num_samples"]
                    for i in self.message_pool["sampled_clients"]
                ]
            )
            / np.sum(
                [
                    self.message_pool[f"client_{i}"]["num_samples"]
                    for i in self.message_pool["sampled_clients"]
                ]
            )
        ).tolist()
        self._load_partial_state(self.aggregate(local_weights, ratio))

        self.update_weights = {}
        sampled_clients = self.message_pool["sampled_clients"]
        for i, client_id in enumerate(sampled_clients):
            # Use the full softmax-weighted row directly.  Same-community
            # clients already received the ``beta`` bonus in the logits, so
            # no additional community-level masking or re-normalization is
            # required here.
            row_weights = sim_matrix[i].tolist()
            self.update_weights[client_id] = self.aggregate(
                local_weights, row_weights
            )

        # The generic trainer evaluates immediately after server.execute().
        # Publish the just-computed personalized states into the current
        # server message so each client's evaluation hook can load them in
        # this same round rather than measuring its pre-aggregation model.
        current_server_message = self.message_pool.setdefault("server", {})
        for client_id, weight in self.update_weights.items():
            current_server_message[f"personalized_{client_id}"] = weight
        current_server_message["personalized_round"] = self.message_pool["round"]

    def aggregate(self, local_weights, ratio=None):
        from collections import OrderedDict

        if not local_weights:
            raise ValueError("Cannot aggregate an empty list of local weights.")

        if ratio is None:
            ratios = [1.0 / len(local_weights)] * len(local_weights)
        else:
            if len(ratio) != len(local_weights):
                raise ValueError(
                    "The number of aggregation ratios must match the number "
                    "of local weight dictionaries."
                )
            ratios = [float(value) for value in ratio]

        # Aggregate one client at a time on CPU.  The previous implementation
        # first multiplied every client's tensor and then torch.stack'ed all
        # copies on GPU.  For fGen.fc_flat.weight this creates a temporary
        # tensor of roughly 56 MiB per community participant and caused the
        # 168 MiB allocation failure seen with three-client communities.
        aggr_theta = OrderedDict()
        with torch.no_grad():
            for name in local_weights[0].keys():
                first = local_weights[0][name].detach().cpu()

                if torch.is_floating_point(first) or torch.is_complex(first):
                    aggregated = torch.zeros_like(first, device="cpu")
                    for client_ratio, theta in zip(ratios, local_weights):
                        source = theta[name].detach().cpu()
                        aggregated.add_(source, alpha=client_ratio)
                else:
                    # Integer/bool buffers cannot be meaningfully averaged.
                    # Preserve the first participant's value, matching the
                    # usual state-dict aggregation convention for buffers.
                    aggregated = first.clone()

                aggr_theta[name] = aggregated
        return aggr_theta

    def send_message(self):
        round_id = self.message_pool["round"]

        if round_id < config["fedavg_pretrain_rounds"]:
            self.message_pool["server"] = {
                "weight": list(self.task.model.parameters())
            }

        elif round_id == config["fedavg_pretrain_rounds"]:
            self.message_pool["server"] = {
                "weight": list(self.task.model.parameters()),
                "client_to_community": self.client_to_community,
                "client_communities": self.client_communities,
                "community_prototypes": self.community_prototypes,
            }
            if config.get("similarity_method") == "community_proxy":
                self.message_pool["server"]["community_proxies"] = self.community_proxies

        elif round_id < config["personalization_start_round"]:
            self.message_pool["server"] = {
                "classifier_weight": self._state_with_prefix("classifier."),
                "generator_weight": self.generator_weight,
                "community_generator_weights": self.community_generator_weights,
                "client_to_community": self.client_to_community,
            }

        else:
            tmp = {}
            if config.get("enable_personalized_aggregation", True):
                personalized_clients = self.message_pool["sampled_clients"]
            else:
                personalized_clients = []
            for client_id in personalized_clients:
                # No personalized model exists before the first phase-3
                # aggregation.  In that bootstrap round the client safely
                # falls back to the global model sent below.
                if client_id in self.update_weights:
                    tmp[f"personalized_{client_id}"] = self.update_weights[
                        client_id
                    ]

            self.message_pool["server"] = {
                "weight": self._state_with_prefix("classifier."),
                "client_to_community": self.client_to_community,
                "generator_weight": self.generator_weight,
                "community_generator_weights": self.community_generator_weights,
            }
            if config.get("enable_personalized_aggregation", True):
                self.message_pool["server"]["proxy"] = self._get_proxy_data()
            if (
                config.get("enable_personalized_aggregation", True)
                and config.get("similarity_method") == "community_proxy"
            ):
                for comm_id, proxy in self.community_proxies.items():
                    self.message_pool["server"][f"community_proxy_{comm_id}"] = proxy
            self.message_pool["server"].update(tmp)

    def _get_proxy_data(self):
        import networkx as nx

        num_graphs, num_nodes = config["n_proxy_graphs"], 100
        G = nx.random_partition_graph(
            [num_nodes] * num_graphs, p_in=0.1, p_out=0, seed=self.args.seed
        )
        from openfgl.flcore.fedcgp.similarity import from_networkx

        data = from_networkx(G)
        data.x = torch.normal(mean=0, std=1, size=(num_nodes * num_graphs, self.task.num_feats))
        return data
