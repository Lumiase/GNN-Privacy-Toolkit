import argparse
import json
import logging
import sys
from datetime import datetime
import torch
import numpy as np

sys.path.append('../src')
from personalized_solitude import PersonalizedServer, PersonalizedClient
from solitude import Server as SolitudeServer, Client as SolitudeClient
from data import make_dataset

parser = argparse.ArgumentParser(description='Personalized Solitude baseline experiment')
parser.add_argument("dataset", type=str)
parser.add_argument("model", type=str)
parser.add_argument("--eps", nargs='*', type=int, help="Epsilon list, e.g. --eps 1 2 5")
parser.add_argument("--personalized_mode", type=str, default="light", choices=["light", "strong"])
args = parser.parse_args()

dataset_name = args.dataset
model_name = args.model
eps_list = args.eps if args.eps else [1, 2, 5]
personalized_mode = args.personalized_mode

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(f"log/personalized_solitude_{dataset_name}_{model_name}_" + datetime.now().strftime('%y%m%d_%H%M%S.txt')),
        logging.StreamHandler(sys.stdout)
    ]
)
logging.info(f"Personalized Solitude与Solitude baseline | 数据集: {dataset_name}, 模型: {model_name}, eps_list: {eps_list}, mode: {personalized_mode}")

with open("output/bl_best_hp_p.json", "r") as f:
    all_p_solitude_hp = json.load(f)
with open("output/bl_best_hp.json", "r") as f:
    all_solitude_hp = json.load(f)

graph = make_dataset(dataset_name, root="../data")
linkless_graph = graph.clone()
linkless_graph.edge_index = None

results = {
    "personalized_solitude": {},
    "solitude": {},
}

for eps in eps_list:

    solitude_hp = all_solitude_hp[dataset_name][model_name]["solitude"][str(eps)]
    p_solitude_hp = all_p_solitude_hp[dataset_name][model_name]["solitude"][str(eps)]

    num_trials = 10
    personal_val_loss_list = []
    personal_test_acc_list = []
    solitude_val_loss_list = []
    solitude_test_acc_list = []
    for trial in range(num_trials):
        logging.info(f"===== eps={eps} 第{trial+1}/{num_trials}轮 =====")
        # PersonalizedSolitude
        p_client = PersonalizedClient(eps=eps, data=graph)
        p_server = PersonalizedServer(eps=eps, data=linkless_graph, personalized_mode=personalized_mode)
        edge_eps = p_server.edge_epsilon_matrix
        logging.info(f"[Eps={eps}] edge_epsilon_matrix: min={edge_eps.min():.4f}, max={edge_eps.max():.4f}, mean={edge_eps.mean():.4f}, std={edge_eps.std():.4f}")
        priv_adj = p_client.AddLDP(edge_epsilon_matrix=edge_eps)
        logging.info(f"[Eps={eps}] Personalized priv_adj: mean={priv_adj.mean():.4f}, std={priv_adj.std():.4f}")
        p_server.receive(priv_adj)
        p_server.estimate()
        log = p_server.fit(model_name, hparam=p_solitude_hp, iter=200)
        # 只保留val最小时的记录
        min_val_loss = log[:,1].min()
        best_test_acc = log[np.argmin(log[:,1]), 2]
        personal_val_loss_list.append(float(min_val_loss))
        personal_test_acc_list.append(float(best_test_acc))

        # 原始Solitude
        c_client = SolitudeClient(eps=eps, data=graph)
        c_server = SolitudeServer(eps=eps, data=linkless_graph)
        priv_adj_s = c_client.AddLDP()
        logging.info(f"[Eps={eps}] Solitude priv_adj: mean={priv_adj_s.mean():.4f}, std={priv_adj_s.std():.4f}")
        c_server.receive(priv_adj_s)
        c_server.estimate()
        log_s = c_server.fit(model_name, hparam=solitude_hp, iter=200)
        min_val_loss_s = log_s[:,1].min()
        best_test_acc_s = log_s[np.argmin(log_s[:,1]), 2]
        solitude_val_loss_list.append(float(min_val_loss_s))
        solitude_test_acc_list.append(float(best_test_acc_s))
        # 新增val_acc输出
        logging.info(f"[Eps={eps}] 第{trial+1}轮 PersonalizedSolitude(val优)acc: {best_test_acc:.4f} | Solitude(val优)acc: {best_test_acc_s:.4f}")

    # 只保留val优test_acc的均值±方差
    results["personalized_solitude"][str(eps)] = [float(np.mean(personal_test_acc_list)), float(np.std(personal_test_acc_list))]
    results["solitude"][str(eps)] = [float(np.mean(solitude_test_acc_list)), float(np.std(solitude_test_acc_list))]
    logging.info(f"[Eps={eps}] PersonalizedSolitude(val最优) mean±std: {np.mean(personal_test_acc_list):.4f} ± {np.std(personal_test_acc_list):.4f}")
    logging.info(f"[Eps={eps}] Solitude(val最优) mean±std:           {np.mean(solitude_test_acc_list):.4f} ± {np.std(solitude_test_acc_list):.4f}")
    logging.info(f"[Eps={eps}] Accuracy提升:              {np.mean(personal_test_acc_list) - np.mean(solitude_test_acc_list):.4f}")

with open('output/personalized_solitude_results.json', 'w') as fp:
    json.dump(results, fp, indent=2)
logging.info("全部实验完成！详细记录已保存。\n结果：")
logging.info(json.dumps(results, indent=2, ensure_ascii=False))

personalized_best_mean = np.mean(personal_test_acc_list)
personalized_best_std = np.std(personal_test_acc_list)
solitude_best_mean = np.mean(solitude_test_acc_list)
solitude_best_std = np.std(solitude_test_acc_list)
print(f"PersonalizedSolitude (val最优时test_acc) mean±std: {personalized_best_mean:.4f} ± {personalized_best_std:.4f}")
print(f"Solitude (val最优时test_acc) mean±std:           {solitude_best_mean:.4f} ± {solitude_best_std:.4f}")
