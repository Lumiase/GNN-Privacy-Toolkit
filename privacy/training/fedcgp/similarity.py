import torch
import numpy as np
import networkx as nx
from torch_geometric.data import Data
from openfgl.flcore.fedcgp.fedcgp_config import config


def compute_similarity_matrix(server):
    method = config.get("similarity_method", "community_constrained")

    if method == "community_constrained":
        return _compute_community_constrained_similarity(server)
    elif method == "community_proxy":
        return _compute_community_proxy_similarity(server)
    else:
        raise ValueError(f"Unknown similarity method: {method}")


def _safe_cosine_similarity(left, right):
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("Functional embeddings must have the same shape")
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator <= 1e-12:
        return 1.0 if np.linalg.norm(left - right) <= 1e-12 else 0.0
    return float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))


def _soft_community_reward_softmax(scores, community_labels):
    """Soft community reward aggregation.

    Instead of hard-masking cross-community clients to zero, this adds a
    bonus ``beta`` to every same-community pair and then computes a global
    softmax:

        z_ij = tau * s_ij + beta * 1(c_i == c_j)
        alpha_ij = exp(z_ij) / sum_k exp(z_ik)

    Parameters
    ----------
    scores : ndarray, shape (n, n)
        Raw pairwise similarity matrix (in [0, 1] after cosine rescaling).
    community_labels : array-like, shape (n,)
        Community index for each sampled client.  A value of ``-1`` means
        "no community assigned" and receives no bonus.

    Returns
    -------
    weights : ndarray, shape (n, n)
        Row-stochastic aggregation weight matrix.  Every row sums to 1.
    """
    tau = float(config["norm_scale"])
    beta = float(config["community_beta"])

    community_labels = np.asarray(community_labels).reshape(-1)
    if community_labels.shape[0] != scores.shape[0]:
        raise ValueError(
            "community_labels length must match the first dimension of scores"
        )

    community_bonus = np.equal.outer(community_labels, community_labels).astype(
        np.float64
    )
    # Clients without a valid community assignment should not contribute a
    # bonus even if their dummy labels happen to match.
    no_community = community_labels == -1
    community_bonus[no_community, :] = 0.0
    community_bonus[:, no_community] = 0.0

    logits = tau * scores + beta * community_bonus
    # Numerically stable row-wise softmax.
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    weights = exp_logits / np.maximum(
        exp_logits.sum(axis=1, keepdims=True), 1e-12
    )
    return weights


def _compute_community_constrained_similarity(server):
    sampled_clients = server.message_pool["sampled_clients"]
    n_clients = len(sampled_clients)

    local_embeddings = []
    local_weights = []
    for i in sampled_clients:
        tmp = server.message_pool[f"client_{i}"]
        local_weights.append(tmp["weight"])
        local_embeddings.append(tmp["functional_embedding"])

    func_sim_matrix = np.zeros((n_clients, n_clients))
    for i in range(n_clients):
        for j in range(n_clients):
            func_sim_matrix[i, j] = _safe_cosine_similarity(
                local_embeddings[i], local_embeddings[j]
            )

    client_to_community = server.message_pool["server"].get("client_to_community", {})
    data_sim_matrix = server.client_similarity_matrix

    # Build the fused similarity matrix for ALL client pairs (no hard mask).
    # Cross-community pairs still receive a data-driven similarity so the
    # soft-community softmax can assign them a small but non-zero weight.
    sim_matrix = np.zeros((n_clients, n_clients))
    community_labels = []
    for i, client_i in enumerate(sampled_clients):
        comm_i = client_to_community.get(client_i, -1)
        community_labels.append(comm_i)
        for j, client_j in enumerate(sampled_clients):
            comm_j = client_to_community.get(client_j, -1)

            data_sim = (
                data_sim_matrix[client_i, client_j].item()
                if data_sim_matrix is not None
                else 0.5
            )
            func_sim = func_sim_matrix[i, j]
            sim_matrix[i, j] = (
                config["similarity_fusion_weight"] * func_sim
                + (1 - config["similarity_fusion_weight"]) * data_sim
            )

    sim_matrix = _soft_community_reward_softmax(sim_matrix, community_labels)

    return sim_matrix, local_weights


def _compute_community_proxy_similarity(server):
    sampled_clients = server.message_pool["sampled_clients"]
    n_clients = len(sampled_clients)

    local_embeddings = []
    local_weights = []
    for i in sampled_clients:
        tmp = server.message_pool[f"client_{i}"]
        local_weights.append(tmp["weight"])
        embedding_key = "community_functional_embedding"
        if embedding_key in tmp:
            local_embeddings.append(tmp[embedding_key])
        else:
            local_embeddings.append(tmp["functional_embedding"])

    client_to_community = server.message_pool["server"].get("client_to_community", {})

    # Compute proxy-based similarity for every client pair (no hard mask).
    sim_matrix = np.zeros((n_clients, n_clients))
    community_labels = []
    for i, client_i in enumerate(sampled_clients):
        comm_i = client_to_community.get(client_i, -1)
        community_labels.append(comm_i)
        for j, client_j in enumerate(sampled_clients):
            sim_matrix[i, j] = _safe_cosine_similarity(
                local_embeddings[i], local_embeddings[j]
            )

    sim_matrix = _soft_community_reward_softmax(sim_matrix, community_labels)

    return sim_matrix, local_weights


def generate_community_proxies(server):
    import networkx as nx
    from torch_geometric.data import Data

    community_proxies = {}
    n_feat = server.task.num_feats
    num_nodes = 100
    n_proxy = config["n_proxy_graphs"]

    for community_id, members in server.client_communities.items():
        if community_id in server.community_prototypes:
            class_proto = server.community_prototypes[community_id]["class"]
            node_features = []
            for node_idx in range(n_proxy * num_nodes):
                class_idx = node_idx % server.task.num_global_classes
                if class_proto[class_idx].norm() > 0:
                    node_features.append(class_proto[class_idx].cpu())
                else:
                    node_features.append(torch.randn(n_feat))
            node_features = torch.stack(node_features, dim=0)
        else:
            node_features = torch.randn(n_proxy * num_nodes, n_feat)

        G = nx.random_partition_graph(
            [num_nodes] * n_proxy, p_in=0.1, p_out=0, seed=server.args.seed + community_id
        )
        data = from_networkx(G)
        data.x = node_features
        community_proxies[community_id] = data

    return community_proxies


def from_networkx(G, group_node_attrs=None, group_edge_attrs=None):
    from collections import defaultdict

    G = G.to_directed() if not nx.is_directed(G) else G
    mapping = dict(zip(G.nodes(), range(G.number_of_nodes())))
    edge_index = torch.empty((2, G.number_of_edges()), dtype=torch.long)
    for i, (src, dst) in enumerate(G.edges()):
        edge_index[0, i] = mapping[src]
        edge_index[1, i] = mapping[dst]

    data = defaultdict(list)
    if G.number_of_nodes() > 0:
        node_attrs = list(next(iter(G.nodes(data=True)))[-1].keys())
    else:
        node_attrs = {}
    if G.number_of_edges() > 0:
        edge_attrs = list(next(iter(G.edges(data=True)))[-1].keys())
    else:
        edge_attrs = {}

    for i, (_, feat_dict) in enumerate(G.nodes(data=True)):
        if set(feat_dict.keys()) != set(node_attrs):
            raise ValueError("Not all nodes contain the same attributes")
        for key, value in feat_dict.items():
            data[str(key)].append(value)

    for i, (_, _, feat_dict) in enumerate(G.edges(data=True)):
        if set(feat_dict.keys()) != set(edge_attrs):
            raise ValueError("Not all edges contain the same attributes")
        for key, value in feat_dict.items():
            key = f"edge_{key}" if key in node_attrs else key
            data[str(key)].append(value)

    for key, value in G.graph.items():
        if key == "node_default" or key == "edge_default":
            continue
        key = f"graph_{key}" if key in node_attrs else key
        data[key] = value

    for key, value in data.items():
        if isinstance(value, (tuple, list)) and isinstance(value[0], torch.Tensor):
            data[key] = torch.stack(value, dim=0)
        else:
            try:
                data[key] = torch.tensor(value)
            except (ValueError, TypeError, RuntimeError):
                pass

    data["edge_index"] = edge_index.view(2, -1)
    data = Data.from_dict(data)

    if group_node_attrs is all:
        group_node_attrs = list(node_attrs)
    if group_node_attrs is not None:
        xs = []
        for key in group_node_attrs:
            x = data[key]
            x = x.view(-1, 1) if x.dim() <= 1 else x
            xs.append(x)
            del data[key]
        data.x = torch.cat(xs, dim=-1)

    if group_edge_attrs is all:
        group_edge_attrs = list(edge_attrs)
    if group_edge_attrs is not None:
        xs = []
        for key in group_edge_attrs:
            key = f"edge_{key}" if key in node_attrs else key
            x = data[key]
            x = x.view(-1, 1) if x.dim() <= 1 else x
            xs.append(x)
            del data[key]
        data.edge_attr = torch.cat(xs, dim=-1)

    if data.x is None and data.pos is None:
        data.num_nodes = G.number_of_nodes()

    return data
