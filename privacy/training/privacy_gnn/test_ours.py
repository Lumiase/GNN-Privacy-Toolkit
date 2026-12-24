# ========== 新增：全局ε实验的控制变量训练函数 ==========
def train_with_denoise_uniform(server, client, model_name, hp, iter=200, lam=1.0, denoise=True, eps=2.0):
    """
    全局ε实验，保证同一组扰动分别用于有/无去噪。
    """
    import numpy as np
    edge_importance = getattr(server, 'edge_importance', None)
    edge_epsilon_matrix = np.full_like(server.edge_epsilon_matrix, eps)  # 全部用全局ε
    # 客户端加全局扰动
    if hasattr(client, "add_ldp_uniform"):
        priv_adj = client.add_ldp_uniform()
    else:
        priv_adj = client.add_ldp(edge_epsilon_matrix=edge_epsilon_matrix)
    server.receive(priv_adj)
    if denoise:
        log = server.fit(
            model_type=model_name,
            hparam=hp,
            iter=iter,
            lam=lam,
            priv_adj=priv_adj,
            edge_importance=edge_importance,
            edge_epsilon_matrix=edge_epsilon_matrix,
        )
    else:
        log = server.fit_no_denoise(
            model_type=model_name,
            hparam=hp,
            iter=iter,
            priv_adj=priv_adj
        )
    val_loss = log[:, 1].min()
    test_acc = log[np.argmin(log[:, 1]), 2]
    return val_loss, test_acc
import argparse
import json
import logging
import sys
from datetime import datetime
import torch
import numpy as np

sys.path.append('../src')
from Ours.server import OursServer
from Ours.client import OursClient  # pyright: ignore[reportUnusedImport]
from Ours.run_ours import run_ours_uniform_no_denoise, run_ours_uniform_with_denoise
# ========== 新增：保证个性化分配一致的训练函数 ==========
def train_with_denoise(server, client, model_name, hp, iter=200, lam=1.0, denoise=True):
    """
    只初始化一次 server/client，分别用有/无去噪训练，保证个性化分配一致。
    """
    import numpy as np
    edge_epsilon_matrix = server.edge_epsilon_matrix  # [N,N]
    edge_importance = getattr(server, 'edge_importance', None)
    # 客户端加扰动
    priv_adj = client.add_ldp(edge_epsilon_matrix=edge_epsilon_matrix)
    server.receive(priv_adj)
    if denoise:
        # 有去噪（权重融合）
        log = server.fit(
            model_type=model_name,
            hparam=hp,
            iter=iter,
            lam=lam,
            priv_adj=priv_adj,
            edge_importance=edge_importance,
            edge_epsilon_matrix=edge_epsilon_matrix,
        )
    else:
        # 无去噪（朴素密集GNN）
        log = server.fit_no_denoise(
            model_type=model_name,
            hparam=hp,
            iter=iter,
            priv_adj=priv_adj
        )
    val_loss = log[:, 1].min()
    test_acc = log[np.argmin(log[:, 1]), 2]
    return val_loss, test_acc
from data import make_dataset

# 命令行参数
parser = argparse.ArgumentParser(description='Test Ours method.')
parser.add_argument("dataset", type=str, help="支持：'cora', 'citeseer', 'lastfm', 'facebook'")
parser.add_argument("model", type=str, help="模型名：'gcn', 'graphsage', 'gat'")
parser.add_argument("--eps", type=float, default=2.0, help="隐私预算epsilon (默认2.0)")
parser.add_argument("--mode", type=str, default="light", help="个性化隐私分配模式: 'light'或'strong'")
parser.add_argument("--repeat", type=int, default=10, help="独立实验次数(默认10)")
parser.add_argument("--iter", type=int, default=200, help="训练轮数(默认200)")
args = parser.parse_args()

# 优先从bl_best_hp.json加载rr与baseline的最优超参数
with open("output/bl_best_hp.json", "r") as f:
    bl_best_hp_all = json.load(f)

with open("output/bl_best_hp_p.json", "r") as f:
    best_hp_p = json.load(f)
# 自适应权重去噪00使用best_hp
best_hp = best_hp_p[args.dataset][args.model]["rr"][str(int(args.eps))]

best_hp_rr = None
try:
    best_hp_rr = bl_best_hp_all[args.dataset][args.model]["rr"][str(int(args.eps))]
except Exception as e:
    logging.warning(f"RR best_hp查询失败，将采用默认: {best_hp}. 错误信息: {e}")

# 设置日志
logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(f"log/test_ours_" + datetime.now().strftime('%y%m%d_%H%M%S.txt')),
        logging.StreamHandler(sys.stdout)
    ])

logging.info(f"Ours方法测试 | 数据集: {args.dataset} | 模型: {args.model} | epsilon: {args.eps} | mode: {args.mode}")

# 加载数据集
graph = make_dataset(args.dataset, root="../data")
linkless_graph = graph.clone()
linkless_graph.edge_index = None


# ========== 新实验流程：只初始化一次 server/client，保证个性化分配一致 ==========
val_loss1_list, test_acc1_list = [], []
val_loss2_list, test_acc2_list = [], []
for i in range(args.repeat):
    # 每次实验都重新初始化 server/client，保证随机性，但两组对比用同一组对象
    server = OursServer(eps=args.eps, data=linkless_graph, personalized_mode=args.mode)
    client = OursClient(eps=args.eps, data=graph)
    # 无去噪（同一组 server/client）
    val_loss2, test_acc2 = train_with_denoise(server, client, args.model, best_hp_rr, iter=args.iter, denoise=False)
    val_loss2_list.append(val_loss2)
    test_acc2_list.append(test_acc2)
    # 有去噪
    val_loss1, test_acc1 = train_with_denoise(server, client, args.model, best_hp, iter=args.iter, denoise=True)
    val_loss1_list.append(val_loss1)
    test_acc1_list.append(test_acc1)


val_loss1_arr = np.array(val_loss1_list)
test_acc1_arr = np.array(test_acc1_list)
val_loss2_arr = np.array(val_loss2_list)
test_acc2_arr = np.array(test_acc2_list)

logging.info("[个性化ε+自适应权重·去噪]......")
logging.info("="*50)
logging.info(f"[个性化ε+自适应权重·去噪] ({args.dataset}) | 最优val_loss均值: {val_loss1_arr.mean():.4f}, 测试acc均值: {test_acc1_arr.mean():.4f} ± {test_acc1_arr.std():.4f}")
logging.info(f"{args.repeat}次独立实验的每次val_loss: {val_loss1_arr}")
logging.info(f"{args.repeat}次独立实验的每次test_acc: {test_acc1_arr}")
logging.info("="*50)

logging.info("[个性化ε+无去噪]......")
logging.info("="*50)
logging.info(f"[个性化ε+无去噪] ({args.dataset}) | 最优val_loss均值: {val_loss2_arr.mean():.4f}, 测试acc均值: {test_acc2_arr.mean():.4f} ± {test_acc2_arr.std():.4f}")
logging.info(f"{args.repeat}次独立实验的每次val_loss: {val_loss2_arr}")
logging.info(f"{args.repeat}次独立实验的每次test_acc: {test_acc2_arr}")
logging.info("="*50)

# exit(0)
# ========== 新实验流程：全局ε去噪/无去噪控制变量对比 ==========
val_loss3_list, test_acc3_list = [], []
val_loss4_list, test_acc4_list = [], []
for i in range(args.repeat):
    server = OursServer(eps=args.eps, data=linkless_graph, personalized_mode=args.mode)
    client = OursClient(eps=args.eps, data=graph)
    # 无去噪
    val_loss3, test_acc3 = train_with_denoise_uniform(server, client, args.model, best_hp_rr, iter=args.iter, denoise=False, eps=args.eps)
    val_loss3_list.append(val_loss3)
    test_acc3_list.append(test_acc3)
    # 有去噪
    val_loss4, test_acc4 = train_with_denoise_uniform(server, client, args.model, best_hp, iter=args.iter, denoise=True, eps=args.eps)
    val_loss4_list.append(val_loss4)
    test_acc4_list.append(test_acc4)

val_loss3_arr = np.array(val_loss3_list)
test_acc3_arr = np.array(test_acc3_list)
val_loss4_arr = np.array(val_loss4_list)
test_acc4_arr = np.array(test_acc4_list)

logging.info("[全局ε+无去噪]......")
logging.info("="*50)
logging.info(f"[全局ε+无去噪] ({args.dataset}) | 最优val_loss均值: {val_loss3_arr.mean():.4f}, 测试acc均值: {test_acc3_arr.mean():.4f} ± {test_acc3_arr.std():.4f}")
logging.info(f"{args.repeat}次独立实验的每次val_loss: {val_loss3_arr}")
logging.info(f"{args.repeat}次独立实验的每次test_acc: {test_acc3_arr}")
logging.info("="*50)

logging.info("[全局ε+权重去噪]......")
logging.info("="*50)
logging.info(f"[全局ε+权重去噪] ({args.dataset}) | 最优val_loss均值: {val_loss4_arr.mean():.4f}, 测试acc均值: {test_acc4_arr.mean():.4f} ± {test_acc4_arr.std():.4f}")
logging.info(f"{args.repeat}次独立实验的每次val_loss: {val_loss4_arr}")
logging.info(f"{args.repeat}次独立实验的每次test_acc: {test_acc4_arr}")
logging.info("="*50)
