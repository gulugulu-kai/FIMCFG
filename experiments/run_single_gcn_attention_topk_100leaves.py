"""在 100Leaves 上运行注意力图与传播图 Top-k 稀疏化实验。"""

import ast
import collections
import json
import logging
import re
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(r"C:\Users\28014\FIMCFG")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from config import get_config
from models.FIMCFG import FIMCFG
from utils.datasets import load_data
from utils.util import get_device, get_mask, setup_seed


SEED = 3
MASK_SEED = 42
MISSING_RATE = 0.5


class RoundCapture(logging.Handler):
    """从训练日志中收集每轮服务器评估指标。"""

    def __init__(self):
        super().__init__()
        self.metrics = []
        self.sparsity_checks = []

    def emit(self, record):
        message = record.getMessage()
        sparse_match = re.search(
            r"客户端 (\d+) 融合图最大非零邻居数=(\d+)；缺失行与全局图一致=(True|False)",
            message,
        )
        if sparse_match:
            self.sparsity_checks.append({
                "client": int(sparse_match.group(1)),
                "max_nonzero_neighbors": int(sparse_match.group(2)),
                "missing_rows_match_global": sparse_match.group(3) == "True",
            })
        match = re.search(r"communication (\d+) scores: (\{.*\})", message)
        if match:
            item = {"round": int(match.group(1)), **ast.literal_eval(match.group(2))}
            for index, existing in enumerate(self.metrics):
                if existing["round"] == item["round"]:
                    self.metrics[index] = item
                    return
            self.metrics.append(item)


def main():
    OUTPUT_ROOT.joinpath("logs").mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.joinpath("results").mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_ROOT / "logs" / "single_gcn_attention_topk_100leaves_seed_3.log"
    result_path = OUTPUT_ROOT / "results" / "single_gcn_attention_topk_100leaves_seed_3.json"
    report_path = OUTPUT_ROOT / "100LEAVES_SINGLE_GCN_ATTENTION_TOPK_REPORT.md"

    config = get_config(0)
    config["missing_rate"] = MISSING_RATE
    config["training"]["data_seed"] = SEED
    device = get_device()
    if device.type != "cuda":
        raise RuntimeError("本次实验要求使用 CUDA，但当前环境未检测到可用 GPU。")

    logger = logging.getLogger("single_gcn_attention_topk_100leaves")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    capture = RoundCapture()
    logger.addHandler(capture)

    logger.info(
        "单GCN+注意力/传播图Top-k；随机种子=%s；掩码种子=%s；设备=%s",
        SEED,
        MASK_SEED,
        device,
    )
    logger.info("配置：%s", json.dumps(config, ensure_ascii=False))

    X_list, Y_list = load_data(config, train_dir=False)
    setup_seed(MASK_SEED)
    mask_np = get_mask(X_list[0].shape[0], MISSING_RATE, config["view_num"])
    X_train_list = [
        torch.from_numpy(np.multiply(features, mask_np[:, idx][:, None])).float().to(device)
        for idx, features in enumerate(X_list)
    ]
    mask = torch.from_numpy(mask_np).long().to(device)

    setup_seed(SEED)
    model = FIMCFG(config).to(device)
    accumulated_metrics = collections.defaultdict(list)
    start = time.perf_counter()
    acc, nmi, ari = model.run_train(
        X_train_list=X_train_list,
        Y_list=Y_list,
        mask=mask,
        logger=logger,
        accumulated_metrics=accumulated_metrics,
        device=device,
    )
    elapsed = round(time.perf_counter() - start, 1)

    result = {
        "model": "单GCN+注意力/传播图Top-k+全局/RBF双目标损失",
        "gcn_branches_per_client": 1,
        "gcn_layers_per_client": 4,
        "encoded_dim": config["Autoencoder"]["gatEncoder1"][0][-1],
        "projected_dim": config["o_dim"],
        "server_fused_dim": config["view_num"] * config["o_dim"],
        "seed": SEED,
        "mask_seed": MASK_SEED,
        "device": str(device),
        "dataset": "100Leaves",
        "missing_rate": MISSING_RATE,
        "n_clusters": config["n_clustering"],
        "pretrain_epoch_per_client": config["training"]["pretrain_epoch"],
        "local_epoch_per_communication": config["training"]["epoch"],
        "communication_rounds": config["training"]["communication"],
        "attention_heads": config["training"]["attention_heads"],
        "attention_alpha": config["training"]["attention_alpha"],
        "attention_topk": config["training"]["attention_topk"],
        "propagation_topk": config["training"]["propagation_topk"],
        "attention_global_bias": config["training"]["attention_global_bias"],
        "rbf_loss_weight": config["training"]["lamb_rbf"],
        "projection_loss_weight": config["training"]["lamb_project"],
        "rbf_temperature": config["training"]["rbf_temperature"],
        "topk": config["topk"],
        "ACC": round(float(acc), 4),
        "NMI": round(float(nmi), 4),
        "ARI": round(float(ari), 4),
        "communication_metrics": [
            {
                "round": item["round"],
                "ACC": round(float(item["accuracy"]), 4),
                "NMI": round(float(item["NMI"]), 4),
                "ARI": round(float(item["ARI"]), 4),
            }
            for item in capture.metrics
        ],
        "sparsity_checks": capture.sparsity_checks,
        "elapsed_seconds": elapsed,
        "branch": "codex/rbf-attention-topk-100leaves",
        "baseline_commit": "8c53c1ca80f18acd690e39ac4d56b9325eaa778b",
        "log": "logs/single_gcn_attention_topk_100leaves_seed_3.log",
    }
    result["best_communication_round_by_ACC"] = max(
        result["communication_metrics"], key=lambda item: item["ACC"]
    )
    comparison_sources = [
        ("原始 FIMCFG", "original_fimcfg_100leaves_seed_3.json"),
        ("同结构、未加入 Top-k 的单 GCN", "single_gcn_full_loss_100leaves_seed_3.json"),
    ]
    result["same_seed_comparisons"] = []
    for label, filename in comparison_sources:
        prior_path = OUTPUT_ROOT / "results" / filename
        if prior_path.exists():
            prior = json.loads(prior_path.read_text(encoding="utf-8"))[0]
            result["same_seed_comparisons"].append(
                {"method": label, "ACC": prior["ACC"], "NMI": prior["NMI"], "ARI": prior["ARI"]}
            )
    result_path.write_text(json.dumps([result], ensure_ascii=False, indent=2), encoding="utf-8")

    round_rows = "\n".join(
        f"| {item['round']} | {item['ACC']:.4f} | {item['NMI']:.4f} | {item['ARI']:.4f} |"
        for item in result["communication_metrics"]
    )
    if not round_rows:
        round_rows = "| 日志未解析到轮次记录 | — | — | — |"
    comparison_rows = "\n".join(
        f"| {item['method']} | {item['ACC']:.4f} | {item['NMI']:.4f} | {item['ARI']:.4f} |"
        for item in result["same_seed_comparisons"]
    )
    comparison_rows += (
        f"\n| 本次单 GCN + Top-k | {result['ACC']:.4f} | "
        f"{result['NMI']:.4f} | {result['ARI']:.4f} |"
    )

    report = f"""# 100Leaves：单 GCN 注意力图 Top-k 实验

## 实验设置

| 参数 | 设置 |
|---|---|
| 代码基线 | 原始 FIMCFG，提交 `{result['baseline_commit']}` |
| 实验分支 | `{result['branch']}` |
| 数据集 | 100Leaves，1600 个样本、3 个视图、100 个类别 |
| 缺失率 | {MISSING_RATE} |
| 随机种子 / 缺失掩码种子 | {SEED} / {MASK_SEED} |
| 客户端预训练 | 每客户端 {result['pretrain_epoch_per_client']} 轮 |
| 本地训练 | 每通信轮、每客户端 {result['local_epoch_per_communication']} 轮 |
| 通信轮数 | {result['communication_rounds']} |
| 设备 | {device} |
| 注意力头数 | {result['attention_heads']} |
| 注意力图 Top-k / 融合传播图 Top-k | {result['attention_topk']} / {result['propagation_topk']} |
| 每客户端 GCN | 1 条编码路径，4 层图卷积 |
| 编码特征 / 聚类特征维度 | {result['encoded_dim']} / {result['projected_dim']} |
| 服务器拼接特征维度 | {result['server_fused_dim']} |
| 图融合系数 α | {result['attention_alpha']} |
| 全局图注意力偏置 | {result['attention_global_bias']} |
| RBF 温度 t / Top-k | {result['rbf_temperature']} / {result['topk']} |
| RBF 图损失权重 λ | {result['rbf_loss_weight']} |
| 投影特征全局图损失权重 | {result['projection_loss_weight']} |

## 方法实现

1. 预训练阶段沿用原始 RBF Top-k 图；服务器首次全局图形成后，正式通信训练只使用一条 4 层 GCN 编码路径。
2. 多头注意力从客户端特征计算动态图，并用全局图提供软先验。四头分数合并后每个可观测样本保留自环及得分最高的 {result['attention_topk'] - 1} 个其他邻居，再重新归一化；当前视图缺失的样本行仍严格由全局图整行覆盖。
3. 按 `A_prop = α A_attn + (1−α) Ā` 融合后，可观测行再次保留自环及得分最高的 {result['propagation_topk'] - 1} 个其他邻居。缺失行不做二次截断，仍直接使用服务器图。四层 GCN 共用这张稀疏传播图。
4. 单 GCN 从 `X` 和 `A_prop` 得到编码特征 `H_tilde`；解码器直接从 `H_tilde` 重构输入 `X_hat`。
5. 图重构仍使用 `||A_hat−Ā||² + λ||A_hat−A_RBF||²`，并保留投影后特征的全局图约束、输入重构和聚类 KL 损失；这些设置与无截断单 GCN 对照一致。
6. 服务器仍拼接三个客户端各 32 维的聚类特征，总维度为 96。

## 稀疏图检查

三个客户端共三轮通信记录了 {len(result['sparsity_checks'])} 次传播图检查；可观测行最大非零邻居数为 {max(item['max_nonzero_neighbors'] for item in result['sparsity_checks'])}，缺失行均与服务器全局图一致：{'是' if all(item['missing_rows_match_global'] for item in result['sparsity_checks']) else '否'}。

## 最终结果

| ACC | NMI | ARI | 用时（秒） |
|---:|---:|---:|---:|
| {result['ACC']:.4f} | {result['NMI']:.4f} | {result['ARI']:.4f} | {elapsed:.1f} |

## 各通信轮指标

| 通信轮 | ACC | NMI | ARI |
|---:|---:|---:|---:|
{round_rows}

按 ACC 计，最佳通信轮为第 {result['best_communication_round_by_ACC']['round']} 轮，ACC = {result['best_communication_round_by_ACC']['ACC']:.4f}；上面的“最终结果”始终采用第 {result['communication_rounds'] - 1} 轮指标。

## 同种子结果对照

| 方法 | ACC | NMI | ARI |
|---|---:|---:|---:|
{comparison_rows}

这些结果使用同样的模型种子、缺失掩码种子和训练轮数，但每种设置仅运行一个种子，只能用于初步对照。

## 结果文件

- 完整训练日志：`{result['log']}`
- 机器可读结果：`results/single_gcn_attention_topk_100leaves_seed_3.json`
- 单随机种子结果仅供初步比较，不代表多次重复实验的均值或方差。
"""
    report_path.write_text(report, encoding="utf-8")
    logger.info("实验完成，耗时 %.1f 秒", elapsed)
    logger.info("报告已保存：%s", report_path)
    logger.info("结果已保存：%s", result_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"中文报告：{report_path}")
    print(f"结果文件：{result_path}")
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


if __name__ == "__main__":
    main()
