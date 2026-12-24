import math

import numpy as np
import torch


def adaptive_average_linkage(
    similarity_matrix,
    client_ids,
    min_communities=None,
    max_communities=None,
    min_silhouette=0.05,
    min_similarity_gap=0.02,
    singleton_penalty=0.05,
    gap_weight=0.5,
    forced_num_communities=None,
    allow_singleton=True,
    max_community_size=None,
    size_balance_weight=0.05,
):
    """Average-linkage clustering with valid community-count constraints.

    Every client is assigned exactly once.  A full dendrogram is built first,
    then the best partition between K_min and K_max is selected using
    silhouette, intra/inter similarity gap, singleton penalty and size balance.
    """
    if isinstance(similarity_matrix, torch.Tensor):
        sim_matrix = similarity_matrix.detach().cpu().numpy()
    else:
        sim_matrix = np.asarray(similarity_matrix, dtype=float)

    client_ids = list(client_ids)
    num_clients = len(client_ids)
    if num_clients == 0:
        return {}, {
            "merge_history": [],
            "num_communities": 0,
            "candidate_scores": {},
        }
    if num_clients == 1:
        return {0: (client_ids[0],)}, {
            "merge_history": [],
            "num_communities": 1,
            "selected_num_communities": 1,
            "candidate_scores": {},
        }

    # The server matrix is indexed by real client IDs.  Subset it when only a
    # subset is explicitly passed to this function.
    if sim_matrix.shape != (num_clients, num_clients):
        sim_matrix = sim_matrix[np.ix_(client_ids, client_ids)]
    sim_matrix = np.nan_to_num(sim_matrix, nan=0.0, posinf=1.0, neginf=0.0)
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
    np.fill_diagonal(sim_matrix, 1.0)

    min_k, max_k = _resolve_community_bounds(
        num_clients,
        min_communities,
        max_communities,
        forced_num_communities,
    )
    if max_community_size is None:
        max_community_size = max(1, math.ceil(num_clients / min_k))
    max_community_size = max(1, int(max_community_size))

    clusters = [[index] for index in range(num_clients)]
    partitions = {num_clients: _copy_partition(clusters)}
    merge_history = []

    while len(clusters) > 1:
        best_score = -float("inf")
        best_pair = None
        for left in range(len(clusters)):
            for right in range(left + 1, len(clusters)):
                score = _compute_merge_score(
                    clusters[left],
                    clusters[right],
                    sim_matrix,
                    singleton_penalty,
                    gap_weight,
                )
                if score > best_score:
                    best_score = score
                    best_pair = (left, right)

        if best_pair is None:
            break
        left, right = best_pair
        merged = clusters[left] + clusters[right]
        clusters = [
            cluster
            for index, cluster in enumerate(clusters)
            if index not in (left, right)
        ]
        clusters.append(merged)
        merge_history.append((left, right, best_score))
        partitions[len(clusters)] = _copy_partition(clusters)

    candidate_scores = {}
    candidate_partitions = {}
    for num_communities in range(min_k, max_k + 1):
        if num_communities not in partitions:
            continue
        partition = _rebalance_partition(
            partitions[num_communities],
            sim_matrix,
            max_community_size,
        )
        if not allow_singleton and any(len(cluster) == 1 for cluster in partition):
            continue
        metrics = _evaluate_partition(
            partition,
            sim_matrix,
            singleton_penalty,
            gap_weight,
            size_balance_weight,
        )
        candidate_partitions[num_communities] = partition
        candidate_scores[num_communities] = metrics

    if not candidate_scores:
        # This should only occur for contradictory user constraints.  Falling
        # back to a rebalanced K_min partition keeps every client assigned.
        selected_k = min_k
        selected_partition = _rebalance_partition(
            partitions[selected_k],
            sim_matrix,
            max_community_size,
        )
        selection_reason = "constraint_fallback"
    else:
        qualified = [
            num_communities
            for num_communities, metrics in candidate_scores.items()
            if metrics["silhouette"] >= min_silhouette
            and metrics["similarity_gap"] >= min_similarity_gap
        ]
        selectable = qualified or list(candidate_scores)
        selected_k = max(
            selectable,
            key=lambda value: candidate_scores[value]["score"],
        )
        selected_partition = candidate_partitions[selected_k]
        selection_reason = (
            "threshold_qualified" if qualified else "best_available"
        )

    _validate_partition(
        selected_partition,
        num_clients,
        min_k,
        max_k,
        max_community_size,
    )
    communities = {
        community_id: tuple(client_ids[index] for index in sorted(cluster))
        for community_id, cluster in enumerate(selected_partition)
    }
    diagnostics = {
        "merge_history": merge_history,
        "num_communities": len(communities),
        "selected_num_communities": selected_k,
        "min_communities": min_k,
        "max_communities": max_k,
        "max_community_size": max_community_size,
        "selection_reason": selection_reason,
        "candidate_scores": candidate_scores,
    }
    return communities, diagnostics


def _resolve_community_bounds(
    num_clients,
    min_communities,
    max_communities,
    forced_num_communities,
):
    if forced_num_communities is not None:
        forced = max(1, min(int(forced_num_communities), num_clients))
        return forced, forced

    if min_communities is None:
        if num_clients <= 2:
            min_k = 1
        else:
            min_k = max(2, math.ceil(num_clients / 4))
    else:
        min_k = int(min_communities)

    if max_communities is None:
        max_k = max(min_k, math.ceil(num_clients / 2))
    else:
        max_k = int(max_communities)

    min_k = max(1, min(min_k, num_clients))
    max_k = max(min_k, min(max_k, num_clients))
    return min_k, max_k


def _copy_partition(partition):
    return [list(cluster) for cluster in partition]


def _rebalance_partition(partition, sim_matrix, max_community_size):
    clusters = _copy_partition(partition)
    while max(len(cluster) for cluster in clusters) > max_community_size:
        source_index = max(range(len(clusters)), key=lambda idx: len(clusters[idx]))
        target_indices = [
            idx
            for idx, cluster in enumerate(clusters)
            if idx != source_index and len(cluster) < max_community_size
        ]
        if not target_indices:
            break

        source = clusters[source_index]
        best_move = None
        best_gain = -float("inf")
        for node in source:
            source_peers = [peer for peer in source if peer != node]
            source_affinity = (
                float(np.mean([sim_matrix[node, peer] for peer in source_peers]))
                if source_peers
                else 0.0
            )
            for target_index in target_indices:
                target = clusters[target_index]
                target_affinity = float(
                    np.mean([sim_matrix[node, peer] for peer in target])
                )
                gain = target_affinity - source_affinity
                if gain > best_gain:
                    best_gain = gain
                    best_move = (node, target_index)

        if best_move is None:
            break
        node, target_index = best_move
        clusters[source_index].remove(node)
        clusters[target_index].append(node)
    return clusters


def _evaluate_partition(
    clusters,
    sim_matrix,
    singleton_penalty,
    gap_weight,
    size_balance_weight,
):
    silhouettes = []
    intra_values = []
    inter_values = []

    for cluster_index, cluster in enumerate(clusters):
        for node in cluster:
            if len(cluster) == 1:
                silhouettes.append(0.0)
                continue
            a_i = float(
                np.mean(
                    [1.0 - sim_matrix[node, peer] for peer in cluster if peer != node]
                )
            )
            other_distances = []
            for other_index, other_cluster in enumerate(clusters):
                if other_index == cluster_index:
                    continue
                other_distances.append(
                    float(
                        np.mean(
                            [1.0 - sim_matrix[node, peer] for peer in other_cluster]
                        )
                    )
                )
            b_i = min(other_distances) if other_distances else a_i
            denominator = max(a_i, b_i)
            silhouettes.append(
                (b_i - a_i) / denominator if denominator > 0 else 0.0
            )

        for left_index, left in enumerate(cluster):
            for right in cluster[left_index + 1 :]:
                intra_values.append(sim_matrix[left, right])

    for left_index, left_cluster in enumerate(clusters):
        for right_cluster in clusters[left_index + 1 :]:
            for left in left_cluster:
                for right in right_cluster:
                    inter_values.append(sim_matrix[left, right])

    silhouette = float(np.mean(silhouettes)) if silhouettes else 0.0
    intra_similarity = float(np.mean(intra_values)) if intra_values else 0.0
    inter_similarity = float(np.mean(inter_values)) if inter_values else 0.0
    similarity_gap = intra_similarity - inter_similarity
    singleton_ratio = sum(len(cluster) == 1 for cluster in clusters) / len(clusters)
    sizes = np.asarray([len(cluster) for cluster in clusters], dtype=float)
    imbalance = float(np.std(sizes) / max(np.mean(sizes), 1.0))
    score = (
        silhouette
        + gap_weight * similarity_gap
        - singleton_penalty * singleton_ratio
        - size_balance_weight * imbalance
    )
    return {
        "score": score,
        "silhouette": silhouette,
        "intra_similarity": intra_similarity,
        "inter_similarity": inter_similarity,
        "similarity_gap": similarity_gap,
        "singleton_ratio": singleton_ratio,
        "size_imbalance": imbalance,
    }


def _compute_merge_score(
    cluster_a,
    cluster_b,
    sim_matrix,
    singleton_penalty,
    gap_weight,
):
    cross_values = [sim_matrix[left, right] for left in cluster_a for right in cluster_b]
    average_similarity = float(np.mean(cross_values)) if cross_values else 0.0
    penalty = (
        singleton_penalty * 0.5
        if (len(cluster_a) == 1) != (len(cluster_b) == 1)
        else 0.0
    )
    internal_values = []
    for cluster in (cluster_a, cluster_b):
        for left_index, left in enumerate(cluster):
            for right in cluster[left_index + 1 :]:
                internal_values.append(sim_matrix[left, right])
    average_internal = float(np.mean(internal_values)) if internal_values else 0.0
    gap = abs(average_similarity - average_internal) if internal_values else 0.0
    return average_similarity - penalty - gap_weight * gap


def _validate_partition(
    partition,
    num_clients,
    min_k,
    max_k,
    max_community_size,
):
    if not min_k <= len(partition) <= max_k:
        raise RuntimeError("Selected community count is outside configured bounds")
    flattened = [node for cluster in partition for node in cluster]
    if len(flattened) != num_clients or set(flattened) != set(range(num_clients)):
        raise RuntimeError("Community partition must assign every client exactly once")
    if any(len(cluster) == 0 for cluster in partition):
        raise RuntimeError("Community partition contains an empty community")
    if any(len(cluster) > max_community_size for cluster in partition):
        raise RuntimeError("Community partition exceeds the maximum community size")
