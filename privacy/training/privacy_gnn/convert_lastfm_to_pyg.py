import numpy as np
import pandas as pd
import json
import os

# ------- 按你给的实际路径来 -------
data_dir = "lastfm_asia_raw/lasftm_asia"  # 
edges_path = os.path.join(data_dir, "lastfm_asia_edges.csv")
features_path = os.path.join(data_dir, "lastfm_asia_features.json")
target_path = os.path.join(data_dir, "lastfm_asia_target.csv")
# -----------------------------------

print("Loading edges...")
# 尝试自动检测是否有表头：如果第一行是字符串，则跳过
try:
    edges = pd.read_csv(edges_path)
    # 检查第一行是否包含非数字值（可能是表头）
    first_row = edges.iloc[0]
    if not all(isinstance(x, (int, np.integer)) or (isinstance(x, (float, np.floating)) and not np.isnan(x)) for x in first_row):
        print("检测到表头，跳过第一行")
        edges = pd.read_csv(edges_path, header=0)
except:
    # 如果读取失败，尝试无表头方式
    edges = pd.read_csv(edges_path, header=None)

# 确保 edge_index 是 int64 类型，并且是 (2, E) 形状
if edges.shape[1] == 2:
    edge_index = edges.values.T.astype(np.int64)  # shape = (2, E)
else:
    raise ValueError(f"Edges file should have 2 columns, got {edges.shape[1]}")
print(f"Edge index shape: {edge_index.shape}, dtype: {edge_index.dtype}")
print(f"Edge index node range: [{edge_index.min()}, {edge_index.max()}]")

print("Loading features...")
with open(features_path, "r") as f:
    feat_dict = json.load(f)

# JSON 形式假设是：{"0": [...], "1": [...], ...}
# 先把节点 id 转成 int，然后排序，保证顺序一致
node_ids = sorted(map(int, feat_dict.keys()))

# 计算所有节点特征的最大长度，用 0 补齐成统一长度
max_len = max(len(feat_dict[str(i)]) for i in node_ids)
x = np.zeros((len(node_ids), max_len), dtype=np.float32)

for idx, nid in enumerate(node_ids):
    v = feat_dict[str(nid)]
    x[idx, :len(v)] = np.array(v, dtype=np.float32)

print("Features shape:", x.shape)

print("Loading labels...")
labels = pd.read_csv(target_path)

# 这里考虑两种常见情况：
# 1) 只有一列：每一行就是一个节点的标签，默认顺序 0..N-1
# 2) 两列：第一列是 node_id，第二列是 label，我们要按 node_ids 对齐
if labels.shape[1] == 1:
    # 单列情况，假设顺序和 node_ids 一致
    y = labels.iloc[:, 0].values
else:
    # 多列情况，假设第一列是节点 id，第二列是标签
    node_col = labels.columns[0]
    label_col = labels.columns[1]
    label_map = dict(
        zip(labels[node_col].astype(int).values,
            labels[label_col].values)
    )
    # 按 node_ids 的顺序生成 y
    y = np.array([label_map[i] for i in node_ids])

print("Labels shape:", y.shape)

# ===== 重要：重新映射节点 ID，确保从 0 开始连续 =====
# 创建节点 ID 映射：原始节点 ID -> 新节点 ID (0, 1, 2, ...)
node_id_map = {old_id: new_id for new_id, old_id in enumerate(node_ids)}
print(f"Node ID mapping: {len(node_ids)} nodes, range [{min(node_ids)}, {max(node_ids)}] -> [0, {len(node_ids)-1}]")

# 重新映射 edge_index 中的节点 ID
# 检查 edge_index 中的所有节点是否都在 node_ids 中
unique_nodes_in_edges = np.unique(edge_index)
missing_nodes = set(unique_nodes_in_edges) - set(node_ids)
if missing_nodes:
    print(f"⚠️  警告: edge_index 中有 {len(missing_nodes)} 个节点不在 features 中: {sorted(list(missing_nodes))[:10]}...")
    # 可以选择：1) 过滤掉这些边，2) 报错，3) 添加这些节点（特征为0）
    # 这里选择过滤掉这些边
    valid_mask = np.isin(edge_index[0], node_ids) & np.isin(edge_index[1], node_ids)
    edge_index = edge_index[:, valid_mask]
    print(f"过滤后 edge_index shape: {edge_index.shape}")

# 应用节点 ID 映射
edge_index_mapped = np.zeros_like(edge_index)
for i in range(edge_index.shape[0]):
    for j in range(edge_index.shape[1]):
        edge_index_mapped[i, j] = node_id_map[edge_index[i, j]]

print(f"重新映射后的 edge_index range: [{edge_index_mapped.min()}, {edge_index_mapped.max()}]")

# 验证数据一致性
assert edge_index_mapped.min() == 0, "节点 ID 应该从 0 开始"
assert edge_index_mapped.max() == len(node_ids) - 1, "节点 ID 应该连续"
assert x.shape[0] == len(node_ids), "特征数量应该等于节点数量"
assert y.shape[0] == len(node_ids), "标签数量应该等于节点数量"

print("Labels shape:", y.shape)

output_path = "lastfm_asia.npz"
np.savez(output_path, features=x, target=y, edges=edge_index_mapped)

print("✔ 已成功生成 lastfm_asia.npz")
print("文件位置：", output_path)
print(f"数据统计:")
print(f"  - 节点数: {len(node_ids)}")
print(f"  - 边数: {edge_index_mapped.shape[1]}")
print(f"  - 特征维度: {x.shape[1]}")
print(f"  - 标签数: {len(np.unique(y))}")

print("edge_index shape:", edge_index_mapped.shape)
print("节点度分布：", np.bincount(edge_index_mapped.flatten()).shape)
print("孤立节点数 (度为0)：", (np.bincount(edge_index_mapped.flatten()) == 0).sum())
print("标签分布：", np.unique(y, return_counts=True))
print("特征维度统计：", x.shape, "均值", x.mean(), "std", x.std())

print("✔ 已成功生成 lastfm_asia.npz")
print("文件位置：", output_path)

