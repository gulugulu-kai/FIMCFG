# -*- coding: utf-8 -*-
"""汇总已完成的固定融合/可靠性迁移对照结果。"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FONT = r'C:\Windows\Fonts\msyh.ttc'
font_manager.fontManager.addfont(FONT)
plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams['axes.unicode_minus'] = False

def load(mode, rate):
    rate_tag = str(rate).replace('.', 'p')
    path = ROOT / 'results' / f'{mode}_missing{rate_tag}_seed3_p200_e200_c3.json'
    return json.loads(path.read_text(encoding='utf-8'))

rates = (0.5, 0.7)
fixed = {r: load('fixed', r) for r in rates}
reliable = {r: load('reliable', r) for r in rates}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
for ax, metric, title in zip(axes, ('ACC', 'NMI', 'ARI'), ('ACC', 'NMI', 'ARI')):
    x = range(len(rates))
    width = 0.34
    ax.bar([i-width/2 for i in x], [fixed[r][metric] for r in rates], width, label='固定 0.5 融合', color='#7c9ed9')
    ax.bar([i+width/2 for i in x], [reliable[r][metric] for r in rates], width, label='可信度迁移', color='#43a878')
    ax.set_xticks(list(x), [f'缺失率 {r:.1f}' for r in rates])
    ax.set_title(title)
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=.25)
axes[0].legend(loc='lower left')
fig.suptitle('100Leaves：固定融合与可靠性图迁移（种子 3）', fontsize=15, fontweight='bold')
plot_path = ROOT / 'results' / 'reliability_graph_transfer_comparison_seed3.png'
fig.savefig(plot_path, dpi=180)
plt.close(fig)

rows = []
for rate in rates:
    for name, result in (('固定融合', fixed[rate]), ('可靠性迁移', reliable[rate])):
        rows.append(f"| {rate:.1f} | {name} | {result['ACC']:.4f} | {result['NMI']:.4f} | {result['ARI']:.4f} | {result['elapsed_seconds']:.1f} |")

purity_rows = []
for rate in rates:
    before = reliable[rate]['graph_purity_missing_rows_original']
    after = reliable[rate]['graph_purity_missing_rows_reweighted']
    for client, (b, a) in enumerate(zip(before, after)):
        purity_rows.append(f'| {rate:.1f} | {client} | {b:.4f} | {a:.4f} | {a-b:+.4f} |')

report = f'''# 可靠性驱动的全局图迁移：初步验证

## 核心假设

服务器构造的全局图边质量并不一致。若按固定比例把全局图和客户端注意力图融合，或对缺失行不加区分地照搬全局图，错误边可能进入单路 GCN 传播。本文档测试一个可证伪的候选方法：服务器根据可观测视图间的 Top-k 邻居共识估计每条全局边的可信度，客户端用可信度重加权全局边，并依每行可信度调整本地图/全局图的融合比例。

## 实现概要

- 分支：`codex/reliability-graph-transfer-100leaves`，从单 GCN + 注意力 Top-k 基线分支创建。
- 服务器对每个视图，只在两个端点都可观测时统计该视图是否支持某条 Top-k 边；用 Beta(1,1) 平滑后的 `confidence=(support+1)/(available+2)` 作为边可信度。
- 客户端把全局图边权乘以可信度并按行恢复原行和；对可观测行，用全局边平均可信度决定本地图/全局图融合比例；缺失行使用可信度重加权后的全局图。
- 固定融合模式作为同一代码分支中的消融对照；两种模式都保持单路 GCN、4 头注意力、Top-k=10、原有图重构/内容重构/KL目标和优化参数。
- 仅用标签计算“缺失行同类边权占比”作为事后诊断，不参与可信度估计或训练。

## 实验设置与聚类结果

数据集为 100Leaves，种子固定为 3、掩码种子 42；各客户端预训练 200 epoch，每轮本地训练 200 epoch，共 3 轮。两种方法使用完全相同的缺失掩码与配置。

| 缺失率 | 方法 | ACC | NMI | ARI | 用时（秒） |
|---:|---|---:|---:|---:|---:|
{chr(10).join(rows)}

![两种融合策略的聚类指标对照](results/{plot_path.name})

## 缺失行图结构诊断

下面的量是修正后全局图在缺失客户端行上的同类边权比例。重加权不会更改非零边集合，只改变既有边的权重；因此该统计显示边权是否更偏向同类，不能单独证明邻居识别率或聚类因果提升。

| 缺失率 | 客户端 | 原图同类边权占比 | 重加权后 | 变化 |
|---:|---:|---:|---:|---:|
{chr(10).join(purity_rows)}

## 初步结论与限制

在种子 3、缺失率 0.7 时，可信度迁移的 ACC/NMI/ARI 均高于固定融合；缺失率 0.5 时 ACC 上升，但 NMI 和 ARI 略低。缺失行同类边权占比在六个客户端/缺失率组合中均上升。结果值得继续研究，但只有一个随机种子、一个数据集和两个缺失率，不能据此声称稳定提升或顶会级新颖性。后续若继续实验，应固定种子 3 扩展缺失率，并用完整视图子集模拟隐藏视图，评估迁移图相对被隐藏视图原始邻居图的 Top-k Recall/Precision；之后再扩展其他数据集。

种子 1 的一次启动在用户要求保持种子 3 后已停止，未完成结果未纳入本报告。

## 文件

- 实验代码：`experiments/run_reliability_graph_transfer.py`
- 对照汇总图：`results/{plot_path.name}`
- 0.5 固定融合结果/日志：`results/fixed_missing0p5_seed3_p200_e200_c3.json` / `logs/fixed_missing0p5_seed3_p200_e200_c3.log`
- 0.5 可靠性迁移结果/日志：`results/reliable_missing0p5_seed3_p200_e200_c3.json` / `logs/reliable_missing0p5_seed3_p200_e200_c3.log`
- 0.7 固定融合结果/日志：`results/fixed_missing0p7_seed3_p200_e200_c3.json` / `logs/fixed_missing0p7_seed3_p200_e200_c3.log`
- 0.7 可靠性迁移结果/日志：`results/reliable_missing0p7_seed3_p200_e200_c3.json` / `logs/reliable_missing0p7_seed3_p200_e200_c3.log`
'''
(ROOT / '可靠性图迁移初步实验报告.md').write_text(report, encoding='utf-8')
print('已生成中文实验报告和指标对照图。')
