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
uv run --no-sync python scripts/convert_new_hea_dataset.py \
  data/New_HEA_dataset.xlsx data/New_HEA_dataset.csv \
  --simplex-tolerance 0.02 \
  --rejected-output data/New_HEA_dataset_rejected_simplex.csv
uv run --no-sync python scripts/add_composition_descriptors.py \
  data/New_HEA_dataset.csv data/element_descriptors_mendeleev.csv \
  data/New_HEA_dataset.csv
```

## 工艺 global state

原始 CSV 的三个数值工艺列都没有真正缺失值；`rolling_pct=0`, `T_anneal=298 K`
和 `t_anneal=0` 是未滚制/未退火的语义值，不是 missing sentinel。因此不再生成三个恒为 0
的 missing flag，数值 context 固定为 5 维：

```text
[
  zscore(rolling_pct),
  zscore(T_anneal),
  zscore(log1p(t_anneal)),
  has_rolling,
  has_anneal
]
```

`has_rolling = rolling_pct > 0`；`has_anneal = T_anneal > 298 K or t_anneal > 0`。
连续量的中位数填补、均值和标准差只在 train partition 拟合，`t_anneal` 先取
`log1p` 以减少长时间尾部的影响。

`process_route` 不直接使用 44 个稀疏原始字符串，而是规范化为 8 个工艺族：
`CAST`, `ARC_OR_INDUCTION_MELT`, `THERMOMECHANICAL`, `SOLUTION_TREATED_WQ`,
`SOLUTION_TREATED_OTHER_COOL`, `POWDER_METALLURGY`, `HEAT_TREATED_OTHER`, `OTHER`。
词表仍只由 train partition 建立；缺失或训练中未见工艺统一使用保留 ID 0。默认类别
embedding 为 4 维，与 5 维数值状态合并后进入 16 维 `GlobalStateEncoder`。

工艺路径应通过消融决定：`no_process_context` 是 chemistry-only，
`numeric_process_only` 只使用上述 5 维数值状态，主模型使用数值状态+规范化 route，
`raw_process_route_categories` 保留原始 route 作为稀疏类别对照。

## 元素 token 与 chemistry/context 分离

每个非零元素表示为 token：

```text
token_i = LayerNorm(sum_k gate_i,k * projection_k(branch_i,k))
```

其中 fraction 表示由 `model.fraction_representation` 控制：

| 配置 | 表示 | 用途 |
|---|---|---|
| `f0` | `[x, log(x)]` | 二维 raw baseline |
| `f1` | `[x, log(x)] -> MLP` | 可学习 fraction 特征 |
| `f2` | linear sinusoidal PE | 线性含量尺度 |
| `f3` | linear PE + log PE | 主模型，同时保留主组分和微量组分分辨率 |

F1/F2/F3 共用 `fraction_feature_dim=32` 的总特征预算；F3 将其平分给
linear/log 两个通道。PE 是连续可导的，不对含量做 round/离散索引，因此仍可用于梯度反向设计。

log 通道的归一化由 `fraction_log_epsilon` 控制（`log(x)/log(epsilon)` 映射到 `[0,1]`）。默认值按本数据集的真实含量分布选定为 `1e-4`：实际含量 0.0002–0.998 占用 92.5% 量程，5–95% 主体占 30%，且仍低于观测到的最小含量 0.0002 因而不饱和。此前的 `1e-8` 只用到 46% / 14.9%，等于把专门用于分辨微量组分的通道压缩到 1/7。对照消融为 `fraction_log_epsilon_1e8`。

主模型的 `token_fusion=gated_sum` 将 mat2vec、fraction 和元素物理描述符分别经过
`Dense(token_dim, GELU)`，再由每个元素 token 自己的 softmax gate 加权相加（gate 零初始化，初始各为
`1/3`），最后做 LayerNorm。批内活跃 token 的平均 gate 用轻量 uniform-KL 约束防止全局单分支塌缩。
`weighted_sum` 保留三个全局权重对照，`concat` 保留拼接后投影对照。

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
source scripts/dev_env.sh
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -e '.[descriptors]'
uv run --no-sync python scripts/fetch_mendeleev_descriptors.py \
  data/element_descriptors_mendeleev.csv \
  --raw-output data/mendeleev_elements_raw.csv \
  --metadata-output data/element_descriptors_mendeleev_metadata.json \
  --mixing-enthalpy-output data/mixing_enthalpy_matminer.csv
```

Mendeleev 提供半径、电负性、质量、密度、Mendeleev 序数、极化率、IE1 等；matminer
Magpie/Miedema 提供 d 电子、内聚能、剪切模量和体积模量。弹性模量由
`E = 9BG / (3B + G)` 派生。完整字段来源和单位见 provenance JSON。
基态晶体结构原始标签保留在元素表中，模型使用 FCC/BCC/HCP/other 四个 one-hot 通道。
主配置对 heat of fusion、G/E/B 模量、IE1、原子量、密度和极化率先取 log 再
z-score，边特征仍使用未变换的原始物理量。`physics27_descriptors` 仅作为删除身份型列的消融，不是默认主模型。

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

每条边现包含 10 个通道：相对金属半径失配、电负性绝对差、相对剪切模量失配、VEC 绝对差、
静态混合焓、`Hmix * 4*x_i*x_j`、`4*x_i*x_j`、有符号内聚能差、有符号电负性差和有符号熔点差。
后两个成分通道在每条合金上动态计算，对角线显式置零；反向设计使用同一可导公式。
HEA 主配置通过 `mat2vec_path: data/mat2vec.csv` 使用从官方预训练模型导出的
200 维 mat2vec 元素向量，并在下游训练中继续微调；`mat2vec_path` 为空时则回退到随机初始化的可训练元素 embedding。

## 不确定性与评估

`YS` 使用完整主任务链：

1. deep ensemble 或 MC-dropout 的 epistemic dispersion；
2. 非交叉 CQR 双侧分位带；
3. 独立 calibration partition 上的 split conformal，默认以**连通组**而非行为交换单元；
4. 按预测 YS 分箱的 Mondrian correction；
5. test partition 上的 90% 总体/分箱覆盖率、区间宽度、proper scoring 和 top-20% / top-10% 指标。

### 为什么不宣称有限样本保证

数据本身违反行级可交换性：1,135 行中只有 573 行带 `source_id`，最大连通组 123 行（10.8%），calibration 内部也存在同成分/同来源的多行。因此 `uncertainty.conformal_unit` 默认为 `"group"`：每个连通组只贡献一个分数（取组内最差的一行，保守），分位数和可用性门槛都按**组数**而不是行数计算，`primary_calibration_units` 与 `primary_calibration_n` 一并输出。`"row"` 保留为消融项 `row_conformal`。所有报告一律称为 empirical marginal coverage，不作无条件的 finite-sample 声明。

### 校准区间不进入物理不可能区

所有连续目标都由 softplus 头产生、数据加载器也拒绝负标签，因此 `YS`/`UTS`/`elongation` 结构上非负。但 conformal 修正本身是无约束加减，未处理时下界会例行跌破 0：修复前 197/197 条测试行的 YS 下界为负，最小 −1061 MPa，`mean_width` 里有一大截是不可能区间。

`uncertainty.enforce_physical_bounds`（默认 `true`）在 `interval` / `lower_bound` / `lower_bound_tensor` 三条路径上统一把下界截断在物理下限。**分位数仍在未截断的分数上拟合，conformal 构造不受影响**；截掉的区域按定义不可能包含观测，因此覆盖率不减、宽度下降。2-epoch smoke 实测：

| | 截断前 | 截断后 |
|---|---|---|
| YS 下界为负 | 197/197 | 0/197 |
| YS 区间宽度 | 2214 | 1627（−27%） |
| UTS 宽度 | 5638 | 3779（−33%） |
| elongation 宽度 | 124 | 73（−41%） |

对照消融为 `unclamped_physical_bounds`。

### 不可约误差下界

`inspect-data` 输出 `irreducible_label_noise`：模型输入（成分 + 工艺上下文）完全相同但标签不同的记录组，其组内离散度就是任何此类模型都无法突破的误差下限。当前数据 YS 有 3 组 / 6 行冲突，最大跨度 559 MPa。测试误差若低于该下界，只能说明模型记住了行身份，而不是学到了化学规律。数据集不再扩充，因此这个下界是固定的、必须随指标一起报告的参照量。

### 解码器松弛差异

稀疏成分解码器训练时使用全元素非零的 Gumbel 软门，推理与反向设计使用硬 top-k。两者的差异不是缺陷而是方法属性，但会随 `decoder_relaxation_gap` 一起写入 `evaluation_context.json`（软/硬重构误差、两者差异、平均活跃元素数），不作为可忽略项默认略过。

CQR 没有 aleatoric variance 头，因此输出列名为 `epistemic_sigma_YS`，不误称为 total sigma。CQR 与 Gaussian 模式都在同一组 q05/q10/q50/q90/q95 上计算 pinball loss，并用两端为零的同一梯形积分近似 CRPS；Gaussian 的闭式 CRPS 只作额外诊断，不用于跨模式消融排名，并另报 test NLL。高性能 10%/20% 检索使用 tie-aware `tail_hit_rate`，同时报告边界并列数和实际集合大小。`UTS` 和 `elongation` 使用各自的异方差头和 normalized-residual conformal 校准，并在 test 上评估双侧覆盖率、单侧 LCB 覆盖率、宽度、CRPS 和 NLL。条件覆盖率的评估边界统一由训练集真实标签分位数确定，不依赖 Mondrian 配置、测试预测或当前模型。校准样本数不足时标记为 unavailable，不会静默退化成裸均值。

`inspect-data` 还会报告来源覆盖率、连通组数、最大组所在 partition 和各 partition 实际比例。当 123 行最大连通组落入 test 时，自动额外输出排除该组后的 YS/UTS/elongation 敏感性指标。

## OOD 留出验证

这些协议全部在**同一个数据集内部**做域外留出，不是独立外部数据源的验证。除非接入真正独立的数据来源，结论只能表述为 OOD holdout，不能表述为 external validation。

`data.split_protocol` 支持五种可复现协议：

| 协议 | test partition 定义 |
|---|---|
| `composition_source` | 基线：按成分和非空 `source_id` 连通组随机留出 |
| `leave_family_out` | 非零元素集合与 `holdout_family` 完全相同的合金 |
| `leave_base_element_out` | 指定元素为最大或并列最大组分，且分数不低于 `base_element_min_fraction` |
| `leave_process_out` | 数值工艺列精确匹配；`process_route` 按规范化工艺族留出 |
| `temporal` | `temporal_column > temporal_cutoff` 的记录 |

所有 OOD 协议都先选择目标行，再将其成分/来源连通组整体并入 test，防止同成分或同论文样本泄漏到训练集。指标只在精确符合协议的 `protocol_target` 行上计算；`inspect-data` 同时报告 `test_protocol_target_rows` 和因连通组闭包额外并入的 `test_group_closure_rows`。OOD test 与 development calibration 不可交换，因此其 conformal 覆盖率只解释为经验 OOD 结果，不声称有限样本边缘覆盖保证。

先生成配置并检查当前数据可运行的基线、最大合金族、Ti 基和 ST-WQ 工艺外推划分：

```bash
uv run --no-sync python scripts/run_ood_holdout.py --inspect-only \
  --families Al,Co,Cr,Fe,Ni \
  --base-elements Ti \
  --process process_route=ST-WQ
```

去掉 `--inspect-only` 即顺序训练并汇总到 `outputs/ood_holdout/ood_holdout_summary.json`。当前 CSV 没有可靠的发表年份列，因此 temporal 协议会 fail loud，不会伪造时间划分；补充 `year` 后可运行：

```bash
uv run --no-sync python scripts/run_ood_holdout.py --no-baseline \
  --temporal-column year --temporal-cutoffs 2020
```

## 多目标反向设计

### 目标集合由数据的相关结构决定

`YS` 与 `UTS` 的 Pearson 相关为 **0.88**（n=415），而 `YS` 与 `elongation` 为 **−0.52**（n=477）。同时最大化 YS 和 UTS 等于对强度轴重复计权，而 UTS 只有 438 条标签、校准有效组仅 46 个。强度—塑性权衡才是这份数据里真实存在的冲突。

2-epoch smoke 上的实测差异很明显：

| 目标集合 | hypervolume | 贡献点 | 退化 |
|---|---|---|---|
| YS + UTS + elongation | 0.0 | 0 / 373 | 是（短板全在 UTS，0.137σ） |
| **YS + elongation** | **0.0153** | **373 / 373** | 否 |

因此论文主结果应报告 **YS–elongation 二目标 front**（`configs/new_hea_ys_elongation.json`，只覆盖 `design` 段，可直接套用同一个训练好的 ensemble），UTS 作为候选报告指标或最低约束；三目标配置保留为消融。

### 生成基数与重建基数分离

数据的元素数分布是 2–10（`{2:42, 3:119, 4:176, 5:416, 6:299, 7:71, 8:4, 9:7, 10:1}`），没有单元素合金。`model.decoder_{min,max}_elements` 因此设为 **2–10**：解码器必须能重建自己的训练行，此前的 1–8 让 8 条 9–10 元记录在 hard inference 下无法复原，同时又允许生成数据中根本不存在的单元素材料。

候选复杂度改由 `design.design_{min,max}_elements`（默认 **2–8**）独立控制，`set_design_element_range` 在设计阶段收窄解码器的活跃支撑，训练后无需重训。配置校验强制 `decoder_min ≤ design_min ≤ design_max ≤ decoder_max`——设计范围只能收窄、不能超出解码器学过的区间。


默认鲁棒目标为 `YS`, `UTS`, `elongation`。排序和梯度精修使用同一组校准后的**方向相关**单侧界：`maximize` 目标用下界（LCB），`minimize` 目标用上界（UCB），两者都保守；候选表同时导出 `lower_bound_*` 和 `upper_bound_*`。`minimum_constraints` 只能作用于 `maximize` 目标，否则配置校验直接报错。每个精修候选使用随机 Chebyshev 标量化方向，滚动理想点避免长迭代饱和。最小性能约束在精修阶段以可行性惩罚生效，最终 Pareto front 仅由可行候选构建。

`UTS = YS + gap` 的结构约束在训练时对 YS 分支保持 `stop_gradient`，使 UTS 残差不会移动主任务头；**梯度精修前会显式关闭该阻断**（`set_yield_gradient_block`），否则前向值含 YS 而梯度只含 gap，优化方向不完整。

`inverse-design` 不接受与训练不一致的数据：它复用保存的配置，只允许覆盖 `design` 段，并用 `data_fingerprint.json`（数据集字节 + 完整 data 配置的 SHA-256）和保存的 split 索引双重校验，防止在模型训练过的行上重新做 conformal 校准。

`design.process_conditions` 留空表示"未指定工艺"：设计上下文按候选数量广播成等长的训练中位数连续量 + 全 0 工艺指示量 + `UNKNOWN` route，而不是空表。
设计报告包含使用训练集固定参考点的标准化 Pareto hypervolume、front 规模、最近邻均匀性、成分多样性，以及 validity、uniqueness、novelty 和候选接受率。

hypervolume 为 0 是参考点支配整个 front 时的合法结果，但单看这个数字无法与"算错了"区分，也会让所有处于该状态的消融并列在 0。因此额外报告 `pareto_points_contributing_to_hypervolume`（front 中在**所有**目标上严格超过参考点的点数）、`hypervolume_is_degenerate` 和 `hypervolume_shortfall_standardized`（每个目标距参考点还差多少，标准化单位），使 0 可解释、可定位到具体目标。

`max_tokens=10` 表示每个合金的最大非零元素数，不是元素词表大小。反向设计使用 decoder 组成的 top-k token，与训练模型的输入形状一致。

## 运行

### 环境必须建在同步目录之外

项目树位于 OneDrive 同步目录内，而 OneDrive 会把符号链接改写成普通文本文件。在树内建 `.venv` 一定会损坏：`.venv/bin/python` 不再是解释器，`pyvenv.cfg` 还可能指向与已装包不同的 Python 版本（本项目此前就出现过 3.12 的包树配 3.13 的解释器头）。因此**不要**在项目目录里运行 `uv sync` / `uv venv`。

```bash
source scripts/dev_env.sh   # 默认建于 ~/.venvs/vibann-px，可用 VIBANN_ENV 覆盖
```

该脚本会在环境不存在时用 Python 3.12 创建并安装 `-e '.[dev]'`，导出 `UV_PROJECT_ENVIRONMENT`，并拒绝任何位于云同步路径下的环境位置。之后所有 `uv run` 都要加 `--no-sync`，否则 uv 会重新在树内生成 `.venv`：

```bash
uv run --no-sync python -m pytest -q

uv run --no-sync python -m VIBANN.cli inspect-data \
  --data data/New_HEA_dataset.csv --config configs/new_hea_dataset.json

uv run --no-sync python -m VIBANN.cli train \
  --data data/New_HEA_dataset.csv \
  --config configs/new_hea_dataset.json \
  --output outputs/new_hea_ensemble

uv run --no-sync python -m VIBANN.cli predict \
  --data data/new_hea_candidates.csv \
  --model outputs/new_hea_ensemble \
  --output outputs/new_hea_predictions.csv

uv run --no-sync python -m VIBANN.cli inverse-design \
  --data data/New_HEA_dataset.csv \
  --model outputs/new_hea_ensemble \
  --output outputs/new_hea_candidates.csv \
  --refined-output outputs/new_hea_refined_candidates.csv

# 只生成并校验每个消融的 resolved config，不启动训练
uv run --no-sync python scripts/run_ablations.py --dry-run
```

主配置为 `configs/new_hea_dataset.json`。`configs/paper_baseline.json` 也已同步到当前 HEA/YS 研究设定，用于保留完整参数版本。
消融矩阵在 `configs/ablations/manifest.json`，包含 F0/F1/F2/F3 fraction 表示对照，以及 element-token/MLP、VIB/deterministic、factorized/single latent、sparse/softmax decoder、ensemble/MC-dropout、CQR/Gaussian 和 Mondrian/global conformal 等对照。

`legacy/vib_attention_nns.py` 是重构前的单文件硬度研究脚本，仅作溯源保留：它不再属于安装包，不被导入、lint 或测试覆盖。
