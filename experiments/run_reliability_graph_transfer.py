# -*- coding: utf-8 -*-
"""对照固定融合与可靠性图迁移；每次运行保存 JSON 和原始日志。"""
import argparse
import ast
import collections
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import get_config
from models.FIMCFG import FIMCFG
from utils.datasets import load_data
from utils.util import get_device, get_mask, setup_seed


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rounds = {}
        self.sparsity = []

    def emit(self, record):
        msg = record.getMessage()
        m = re.search(r'communication (\d+) scores: (\{.*\})', msg)
        if m:
            scores = ast.literal_eval(m.group(2))
            self.rounds[int(m.group(1))] = {k: float(scores[k]) for k in ('accuracy', 'NMI', 'ARI')}
        m = re.search(r'客户端 (\d+) 融合图最大非零邻居数=(\d+)；缺失行与全局图一致=(True|False)', msg)
        if m:
            self.sparsity.append({'client': int(m.group(1)), 'max_neighbors': int(m.group(2)),
                                  'missing_rows_match_expected': m.group(3) == 'True'})


def weighted_purity(graph, labels, rows):
    """仅用真标签评估同类边权占比，不参与训练。"""
    same = torch.as_tensor(labels, device=graph.device).reshape(-1, 1)
    same = (same == same.T).float()
    if not bool(rows.any()):
        return None
    chosen = graph[rows]
    mass = chosen.sum().item()
    return float((chosen * same[rows]).sum().item() / mass) if mass > 0 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['fixed', 'reliable'], required=True)
    parser.add_argument('--missing-rate', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--pretrain-epochs', type=int, default=200)
    parser.add_argument('--local-epochs', type=int, default=200)
    parser.add_argument('--communications', type=int, default=3)
    args = parser.parse_args()
    config = get_config(0)
    config['missing_rate'] = args.missing_rate
    config['training']['data_seed'] = args.seed
    config['training']['pretrain_epoch'] = args.pretrain_epochs
    config['training']['epoch'] = args.local_epochs
    config['training']['communication'] = args.communications
    config['training']['reliability_enabled'] = args.mode == 'reliable'
    device = get_device()
    if device.type != 'cuda':
        raise RuntimeError('实验要求 CUDA GPU')
    stem = f"{args.mode}_missing{str(args.missing_rate).replace('.', 'p')}_seed{args.seed}_p{args.pretrain_epochs}_e{args.local_epochs}_c{args.communications}"
    (ROOT / 'logs').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    log_path = ROOT / 'logs' / f'{stem}.log'
    result_path = ROOT / 'results' / f'{stem}.json'
    logger = logging.getLogger('reliability_graph_transfer')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(file_handler)
    capture = Capture()
    logger.addHandler(capture)
    X_list, Y_list = load_data(config, train_dir=False)
    setup_seed(42)
    mask_np = get_mask(len(X_list[0]), args.missing_rate, config['view_num'])
    X_train = [torch.from_numpy(np.multiply(x, mask_np[:, i][:, None])).float().to(device)
               for i, x in enumerate(X_list)]
    mask = torch.from_numpy(mask_np).long().to(device)
    setup_seed(args.seed)
    model = FIMCFG(config).to(device)
    start = time.perf_counter()
    acc, nmi, ari = model.run_train(X_train, Y_list, mask, logger,
                                    collections.defaultdict(list), device)
    elapsed = time.perf_counter() - start
    baseline_purity = []
    reliable_purity = []
    with torch.no_grad():
        for i in range(config['view_num']):
            missing = ~mask[:, i].bool()
            baseline_purity.append(weighted_purity(model.adj_glo, Y_list[0], missing))
            weighted = model.client_list[i]._build_reliable_global(model.adj_glo, model.graph_confidence)
            reliable_purity.append(weighted_purity(weighted, Y_list[0], missing))
    result = {
        'mode': args.mode, 'dataset': config['dataset'], 'missing_rate': args.missing_rate,
        'seed': args.seed, 'mask_seed': 42, 'device': str(device),
        'pretrain_epochs': args.pretrain_epochs, 'local_epochs': args.local_epochs,
        'communications': args.communications, 'ACC': float(acc), 'NMI': float(nmi), 'ARI': float(ari),
        'rounds': capture.rounds, 'sparsity': capture.sparsity,
        'graph_purity_missing_rows_original': baseline_purity,
        'graph_purity_missing_rows_reweighted': reliable_purity,
        'confidence_mean': float(model.graph_confidence.mean().item()),
        'elapsed_seconds': round(elapsed, 2), 'log': str(log_path.relative_to(ROOT)),
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'result': str(result_path), 'ACC': acc, 'NMI': nmi, 'ARI': ari,
                      'elapsed_seconds': result['elapsed_seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
