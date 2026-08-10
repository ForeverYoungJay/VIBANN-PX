# VIBANN-PX

VIBANN-PX 现已转为面向 HEA 力学性能的多任务和多目标反向设计框架。当前主任务为屈服强度 `YS`，辅助任务为 `UTS` 和 `elongation_pct`；硬度 `HV` 不参与当前数据集的训练、不确定性评估或反向设计。

## 项目模块

| 模块 | 职责 |
|---|---|
| `VIBANN/data.py` | 数据校验、simplex 归一化、元素 token、组成/来源分组划分、训练集缩放 |
| `VIBANN/model.py` | 元素 token Transformer、factorized VIB、非交叉分位数头、结构化强度头和成分解码器 |
| `VIBANN/training.py` | masked multi-task loss、YS 高性能尾部损失、自适应 beta、ensemble 训练与保存 |
| `VIBANN/uncertainty.py` | CQR / Gaussian 主任务不确定性、Mondrian conformal、辅助任务校准 |
| `VIBANN/inverse_design.py` | chemistry latent GMM、鲁棒多目标 Pareto 排序、Chebyshev 梯度精修 |
| `VIBANN/evaluation.py` | YS 点预测、top-20% / top-10% 尾部指标、区间覆盖率与宽度 |

## 当前数据集

原始工作簿保留为 `data/New_HEA_dataset.xlsx`，规范化输入为 `data/New_HEA_dataset.csv`：

- 1,135 条通过 simplex 容差检查的材料记录，28 个元素列，单条最多 10 个非零元素；
- `YS` 1,107 条，`UTS` 438 条，`elongation_pct` 492 条；
- 13 个原始合金级物理描述符，以及 18 个由元素属性和组成派生的统计描述符；
- 数值工艺状态：`rolling_pct`, `T_anneal`, `t_anneal`；
- 类别工艺状态：`process_route`。

详细的字段解释和数据质量处理见 `data/New_HEA_dataset_profile.md`。可重复转换：

```bash
uv run python scripts/convert_new_hea_dataset.py \
  data/New_HEA_dataset.xlsx data/New_HEA_dataset.csv \
  --simplex-tolerance 0.02 \
  --rejected-output data/New_HEA_dataset_rejected_simplex.csv
uv run python scripts/add_composition_descriptors.py \
  data/New_HEA_dataset.csv data/element_descriptors_mendeleev.csv \
  data/New_HEA_dataset.csv
```

## 元素 token 与 chemistry/context 分离

每个非零元素表示为 token：

```text
token_i = projection([element_embedding_i, fraction_i, log(fraction_i), descriptor_i])
```

Transformer 仅编码化学组成；工艺状态进入独立 context encoder：

```text
z_chemical = ChemicalVIB(element_tokens)
z_context  = ContextVIB(process_state)
properties = Heads([z_chemical, z_context])
composition_reconstruction = Decoder(z_chemical)
```

`YS` 是由 `data.primary_task` 驱动的真正主任务，不再是配置中的装饰字段。CQR 模式输出 q05/q10/q50/q90/q95，通过累积正增量结构保证分位数不交叉和强度为正。点预测位于 q50–q95 之间，保留对高强度尾部的上偏自由度。`UTS` 头在物理空间结构化保证 `UTS >= YS > 0`。

31 个合金级描述符从训练 partition 拟合标准化参数，并作为 `z_chemical` 的辅助重建目标。它们不作为预测输入：其中 18 个新字段由组成确定性计算，无需在反向设计时作为额外先验。

## Mendeleev 元素描述符

28 种元素的 32 维模型描述符已从 Mendeleev 1.2.0 和 matminer 0.10.1 导出到
`data/element_descriptors_mendeleev.csv`，并在 `configs/new_hea_dataset.json` 中启用。数据库原始
`elements` 表保存为 `data/mendeleev_elements_raw.csv`，字段单位、换算和碳的相变温度特例见
`data/element_descriptors_mendeleev_metadata.json`。

可重复导出：

```bash
uv sync --python 3.12 --extra descriptors
uv run python scripts/fetch_mendeleev_descriptors.py \
  data/element_descriptors_mendeleev.csv \
  --raw-output data/mendeleev_elements_raw.csv \
  --metadata-output data/element_descriptors_mendeleev_metadata.json \
  --mixing-enthalpy-output data/mixing_enthalpy_matminer.csv
```

Mendeleev 提供半径、电负性、质量、密度、Mendeleev 序数、极化率、IE1 等；matminer
Magpie/Miedema 提供 d 电子、内聚能、剪切模量和体积模量。弹性模量由
`E = 9BG / (3B + G)` 派生。完整字段来源和单位见 provenance JSON。
基态晶体结构原始标签保留在元素表中，模型使用 FCC/BCC/HCP/other 四个 one-hot 通道。

合金级统计包括平均金属半径 `RM_avg`, `chi_avg`, `G_avg`, `B_avg`, atomic-volume/d-electron/
Mendeleev-number/polarizability/IE1/electron-affinity 的加权均值和标准差，以及
`Mendeleev_range` 和 `d_valence_fraction`。标准差定义为
`sqrt(sum(x_i * (p_i - p_avg)^2))`。

## 物理边偏置的当前状态

元素级描述符与 matminer `MixingEnthalpy` 的 378 个完整无序元素对已用于
pairwise attention bias。HEA 配置现设置：

```json
{"model": {"use_physical_edge_bias": true}}
```

每条边包含原子半径差、电负性差、混合焓、VEC 差、熔点差和内聚能差。
`mat2vec_path` 为空时仍使用可训练元素 embedding。

## 不确定性与评估

`YS` 使用完整主任务链：

1. deep ensemble 或 MC-dropout 的 epistemic dispersion；
2. 非交叉 CQR 双侧分位带；
3. 独立 calibration partition 上的 split conformal；
4. 按预测 YS 分箱的 Mondrian correction；
5. test partition 上的 90% 总体/分箱覆盖率、区间宽度、proper scoring 和 top-20% / top-10% 指标。

CQR 没有 aleatoric variance 头，因此输出列名为 `epistemic_sigma_YS`，不误称为 total sigma。CQR 与 Gaussian 模式都在同一组 q05/q10/q50/q90/q95 上计算 pinball loss，并用两端为零的同一梯形积分近似 CRPS；Gaussian 的闭式 CRPS 只作额外诊断，不用于跨模式消融排名，并另报 test NLL。高性能 10%/20% 检索使用 tie-aware `tail_hit_rate`，同时报告边界并列数和实际集合大小。`UTS` 和 `elongation` 使用各自的异方差头和 normalized-residual conformal 校准，并在 test 上评估双侧覆盖率、单侧 LCB 覆盖率、宽度、CRPS 和 NLL。条件覆盖率的评估边界统一由训练集真实标签分位数确定，不依赖 Mondrian 配置、测试预测或当前模型。校准样本数不足时标记为 unavailable，不会静默退化成裸均值。

`inspect-data` 还会报告来源覆盖率、连通组数、最大组所在 partition 和各 partition 实际比例。当 123 行最大连通组落入 test 时，自动额外输出排除该组后的 YS/UTS/elongation 敏感性指标。

## 多目标反向设计

默认鲁棒目标为 `YS`, `UTS`, `elongation`。排序和梯度精修使用同一组校准后单侧下界；每个精修候选使用随机 Chebyshev 标量化方向，滚动理想点避免长迭代饱和。最小性能约束在精修阶段以可行性惩罚生效，最终 Pareto front 仅由可行候选构建。
设计报告包含使用训练集固定参考点的标准化 Pareto hypervolume、front 规模、最近邻均匀性、成分多样性，以及 validity、uniqueness、novelty 和候选接受率。

`max_tokens=10` 表示每个合金的最大非零元素数，不是元素词表大小。反向设计使用 decoder 组成的 top-k token，与训练模型的输入形状一致。

## 运行

```bash
uv sync --python 3.12 --extra dev

uv run python -m VIBANN.cli inspect-data \
  --data data/New_HEA_dataset.csv --config configs/new_hea_dataset.json

uv run python -m VIBANN.cli train \
  --data data/New_HEA_dataset.csv \
  --config configs/new_hea_dataset.json \
  --output outputs/new_hea_ensemble

uv run python -m VIBANN.cli predict \
  --data data/new_hea_candidates.csv \
  --model outputs/new_hea_ensemble \
  --output outputs/new_hea_predictions.csv

uv run python -m VIBANN.cli inverse-design \
  --data data/New_HEA_dataset.csv \
  --model outputs/new_hea_ensemble \
  --output outputs/new_hea_candidates.csv \
  --refined-output outputs/new_hea_refined_candidates.csv

# 只生成并校验每个消融的 resolved config，不启动训练
uv run python scripts/run_ablations.py --dry-run
```

主配置为 `configs/new_hea_dataset.json`。`configs/paper_baseline.json` 也已同步到当前 HEA/YS 研究设定，用于保留完整参数版本。
消融矩阵在 `configs/ablations/manifest.json`，共 16 项：除 element-token/MLP、VIB/deterministic、factorized/single latent、sparse/softmax decoder、ensemble/MC-dropout、CQR/Gaussian 和 Mondrian/global conformal 外，还包含无物理边、无 tail-aware loss、无合金描述符监督、YS 单任务、无 family weighting 及 weighted-sum 精修对照。
