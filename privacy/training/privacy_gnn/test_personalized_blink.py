import argparse
import json
import logging
import sys
from datetime import datetime
import torch
import numpy as np

sys.path.append('../src')
from personalized_blink import PersonalizedServer, PersonalizedClient
from blink import Client as BlinkClient, Server as BlinkServer
from data import make_dataset

parser = argparse.ArgumentParser(description='Compare Personalized Blink (fit_with_denoise) vs Original Blink (fit)')
parser.add_argument("dataset", type=str, help="Dataset, one of 'cora', 'citeseer', etc.")
parser.add_argument("model", type=str, help="Model name, 'gcn', 'graphsage' or 'gat'.")
parser.add_argument("--eps", type=float, default=2.0, help="Privacy budget epsilon (default: 2.0)")
parser.add_argument("--variant", type=str, default="hybrid", help="Variant: 'hard', 'soft', or 'hybrid'")
parser.add_argument("--personalized_mode", type=str, default="light", choices=["light", "strong"], help="个性化隐私保护强度")
args = parser.parse_args()

variant_map = {"hard": 0, "soft": 1, "hybrid": 2}
variant = variant_map[args.variant]

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(f"log/test_personalized_compare_" + datetime.now().strftime('%y%m%d_%H%M%S.txt')),
        logging.StreamHandler(sys.stdout)
    ])

logging.info(f"个性化Blink（去噪）与原始Blink实验对比 | 数据集: {args.dataset} | 模型: {args.model} | eps: {args.eps} | variant: {args.variant}")

with open("output/best_hp.json", "r") as f:
    all_best_hp = json.load(f)
best_hp = all_best_hp[args.variant][args.dataset][args.model][str(int(args.eps))]

with open("output/best_hp_p.json", "r") as f:
    all_best_hp_p = json.load(f)
best_hp_p = all_best_hp_p[args.variant][args.dataset][args.model][str(int(args.eps))]

graph = make_dataset(args.dataset, root="../data")
linkless_graph = graph.clone()
linkless_graph.edge_index = None

num_trials = 1
origin_acc_list = []
denoise_acc_list = []
origin_val_loss_list = []
denoise_val_loss_list = []
origin_test_acc_list = []
denoise_test_acc_list = []

for trial in range(num_trials):
    logging.info(f"===== 第{trial+1}/{num_trials}轮实验 =====")
    # -- 个性化Blink + 去噪
    p_client2 = PersonalizedClient(eps=args.eps, delta=best_hp_p["delta"], data=graph)
    p_server2 = PersonalizedServer(eps=args.eps, delta=best_hp_p["delta"], data=linkless_graph, variant=variant, personalized_mode=args.personalized_mode)
    priv_adj2, priv_deg2 = p_client2.AddLDP()
    p_server2.receive(priv_adj2, priv_deg2)
    p_server2.estimate()
    log2 = p_server2.fit_with_denoise(args.model, hparam=best_hp_p, iter=100)
    denoise_acc = log2[-1, 2]
    denoise_acc_list.append(denoise_acc)
    # 新增val最小loss時對應的test_acc
    min_val_loss2 = log2[:,1].min()
    best_test_acc2 = log2[np.argmin(log2[:,1]), 2]
    denoise_val_loss_list.append(float(min_val_loss2))
    denoise_test_acc_list.append(float(best_test_acc2))
    logging.info(f"个性化Blink+去噪 fit_with_denoise完成，最终测试准确率: {best_test_acc2:.4f}")
    # -- 原始Blink基线
    blink_client = BlinkClient(eps=args.eps, delta=best_hp["delta"], data=graph)
    blink_server = BlinkServer(eps=args.eps, delta=best_hp["delta"], data=linkless_graph, variant=variant)
    priv_adj, priv_deg = blink_client.AddLDP()
    blink_server.receive(priv_adj, priv_deg)
    blink_server.estimate()
    log = p_server2.fit(args.model, hparam=best_hp, iter=100)
    origin_acc = log[-1, 2]
    origin_acc_list.append(origin_acc)
    # 新增val最小loss時對應的test_acc
    min_val_loss = log[:,1].min()
    best_test_acc = log[np.argmin(log[:,1]), 2]
    origin_val_loss_list.append(float(min_val_loss))
    origin_test_acc_list.append(float(best_test_acc))
    logging.info(f"原始Blink fit完成，最终测试准确率: {best_test_acc:.4f}")


origin_mu, origin_std = np.mean(origin_test_acc_list), np.std(origin_test_acc_list)
denoise_mu, denoise_std = np.mean(denoise_test_acc_list), np.std(denoise_test_acc_list)
logging.info("="*60)
logging.info(f"原始Blink 10次(val最优时test_acc): {origin_test_acc_list}")
logging.info(f"去噪Blink 10次(val最优时test_acc): {denoise_test_acc_list}")
logging.info(f"原始Blink均值±方差 (val最优): {origin_mu:.4f} ± {origin_std:.4f}")
logging.info(f"个性化Blink+去噪均值±方差 (val最优): {denoise_mu:.4f} ± {denoise_std:.4f}")
logging.info(f"准确率提升/下降: {denoise_mu - origin_mu:.4f}")
logging.info("="*60)