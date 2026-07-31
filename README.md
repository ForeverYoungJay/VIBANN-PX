# VIBANN-PX

这是论文 VIBANN 方法代码的模块化版本。旧的 5040 行脚本仍保留在
`VIBANN/vib_attention_nns.py`，但新流程不会导入或执行它。

## 六个功能模块

| 模块 | 职责 |
|---|---|
| `VIBANN/data.py` | CSV 校验、simplex 归一化、多任务 mask、按成分分组的划分与缩放 |
| `VIBANN/model.py` | 元素 token、物理边 Transformer、分层 VIB、多任务预测头与解码器 |
| `VIBANN/training.py` | masked multi-task loss、自适应 beta、early stopping、模型保存 |
| `VIBANN/uncertainty.py` | aleatoric/epistemic 分解、独立校准集上的 conformal calibration |
| `VIBANN/inverse_design.py` | GMM 潜空间、候选采样、梯度优化和四项候选门控 |
| `VIBANN/evaluation.py` | 总体/高硬度尾部指标、覆盖率和预测表 |

配置集中在 `VIBANN/config.py`，命令行入口为 `VIBANN/cli.py`。

## 数据约定

CSV 必须包含元素含量列（例如 `B`, `Fe`, `Nb`）。`Load` 列可整列缺失；
无硬度标签时允许未知载荷。支持的任务标签为：

- `HV`：载荷相关 Vickers 硬度；
- `P_glass`：形成完全非晶的概率或 0/1 标签；
- `Tg`, `Tx`, `Tl`, `Delta_Tx`：特征温度与过冷液相区间；
- `Dc`：临界铸造尺寸；`E`：弹性模量；`rho`：密度。

标签单元格可以缺失，标签列也可整列不存在，样本不会因标签不完整被删除。只有当 `HV`
存在时，同行 `Load` 才必须为正数。可选工艺列为 `D_cast`, `R_cool`,
`T_anneal`, `t_anneal`, `synthesis_method`, `sample_type`。完整表头见
`data/multitask_dataset_template.csv`。

元素含量可以使用原子百分数或比例，加载时统一投影到和为 1 的 simplex。完全相同的
成分即使载荷不同也会保留在同一个 partition，避免跨集合泄漏。
正式多源数据建议在配置中显式填写 `data.element_columns`。`sample_id`,
`source_id`, `doi`, `reference`, `year`, `units` 等列作为 metadata 排除；当
`source_id` 存在时，同一文献数据和重复成分会通过连通分组保留在同一 partition。

可用 `data.column_units` 声明输入单位。内部标准为 `Load=N`, 温度 `K`, `Dc/D_cast=mm`,
`E=GPa`, `rho=g/cm3`, `t_anneal=s`。支持常见的 mN/gf/kgf、摄氏度、MPa/Pa、
kg/m3、min/h 转换。

## 元素 token 表示

固定 56 维输入已经被替换。每个实际存在的元素构成一个 token：

```text
token_i = projection(concat(
            mat2vec_i,
            [fraction_i, log(fraction_i)],
            physical_descriptors_i
          ))
```

不同合金通过 padding 对齐，padding 和零含量元素在 Transformer attention 中被 mask。
默认使用两层、四头 Transformer，然后以可学习的 masked attention pooling 得到合金表示。

## Composition graph 与物理 attention bias

每一对有效元素 token 都带有六维物理边：

```text
r_ij = [
  abs(atomic_radius_i - atomic_radius_j),
  abs(electronegativity_i - electronegativity_j),
  mixing_enthalpy_ij,
  abs(VEC_i - VEC_j),
  melting_point_i - melting_point_j,
  cohesive_energy_i - cohesive_energy_j
]
```

各边特征在元素对空间标准化，由 edge MLP 生成每个 attention head 独立的 bias：

```text
attention_ij = softmax(Q_i K_j^T / sqrt(d_head) + edge_mlp(r_ij))
```

半径、电负性和 VEC 差为对称边；熔点和内聚能差为有向边；二元混合焓为对称边。
padding 节点及相关边全部被 mask。为保持化学潜变量可识别，composition graph 不读取
载荷或工艺状态；这些条件由独立 context encoder 建模。

## 工艺与测试 global state

global state 对应：

```text
u = [
  standardized(D_cast),
  standardized(R_cool),
  standardized(T_anneal),
  standardized(t_anneal),
  missing flags for the four process values,
  embedding(synthesis_method),
  embedding(sample_type)
]
```

连续变量的中位数填补、均值和标准差只从训练 partition 计算。缺失值同时保留独立标志，
因此“未知冷却速率”不会和“恰好等于训练均值”混淆。类别词表也只从训练集建立；未知、
缺失及新类别使用 ID 0。

global-state encoder 只连接 context VIB，不回流到化学图编码器，从结构上减少化学和
工艺信息互相污染。`Load` 不进入 context encoder，只作为独立输入进入最后的
硬度曲线，因此改变载荷不会改变 `theta_H`，也不会改变其他物性。

## Factorized Hierarchical VIB

模型使用两个独立信息瓶颈：

```text
z_chemical = ChemicalVIB(composition_graph)
z_context  = ContextVIB(global_state)

theta_H      = HardnessHead(concat(z_chemical, z_context))
predicted_HV = H_inf + A * Load^(-p)
other_tasks  = TaskHeads(concat(z_chemical, z_context))
decoded_composition = CompositionDecoder(z_chemical)
```

模型的监督输出为：

```text
[HV(Load), P_glass, Tg, Tx, Tl, Delta_Tx, Dc, E, rho]
```

`HV(Load)` 默认使用结构化 quantile ISE 曲线。所有分位数共享 exponent，
`H_inf` 和 `A` 使用累积正值增量，因此任意正载荷下都不会 quantile crossing：

```text
HV(Load) = H_inf + A * Load^(-p),  H_inf > 0, A > 0, p_min <= p <= p_max
```

这保证同一材料的硬度—载荷曲线连续且单调。热学头在物理空间参数化为
`Tg=softplus(a)`, `Tx=Tg+softplus(b)`, `Tl=Tx+softplus(c)`；`Dc/E/rho`
也是正值物理输出，然后才转回标准化空间计算 loss。

训练使用逐任务 mask：

```text
L = sum_t w_t * sum_i(m_it * L_it) / sum_i(m_it)
```

`m_it=0` 的缺失标签对该任务的损失贡献为零。回归任务的标准化参数只用训练集已观测值拟合；
`P_glass` 使用 binary cross-entropy，其他物性使用 MSE。任务权重在
`training.task_loss_weights` 中配置。
只在 `P_glass/Delta_Tx/Dc` 标签共同存在的 batch 上，模型可使用低权重正相关
GFA consistency 正则；联合标注少于 `training.gfa_min_joint_labels=8` 时该项严格为零，
避免小样本方差导致相关系数梯度爆炸。它不假设三者存在确定函数关系，并可消融。

成分解码器使用 Gumbel selector 学习每个元素的存在概率，推理时根据概率阈值自动
决定元素数，然后对选中元素的正值含量做 masked simplex 归一化。未选元素严格
为 0，并保证非负且总和为 1。`decoder_min_elements`, `decoder_max_elements`,
`decoder_presence_threshold` 和 `decoder_sparsity_weight` 控制可变元素数与稀疏度。

两个 VIB 分别维护 KL/dimension、beta 和目标信息预算。默认 chemical latent 为 16 维，
context latent 为 4 维；默认目标 KL/dimension 分别为 0.15 和 0.10。成分 decoder 与
context latent 没有计算图连接，因此改变载荷或制备条件不会改变重构成分。

硬度不确定性模式互斥：`cqr` 使用非交叉分位曲线，包括 q50 在内的所有分位
均使用各自的 pinball loss；对外报告的 tail-aware 点估计由 q50–q95 门控另行学习。
`gaussian_nll` 使用均值曲线与 log-variance。不会把 NLL 和 pinball 叠到同一个头上。
点预测同时报告 RMSE/MAE/R² 及高硬度尾部子集指标。

## Deep ensemble、异方差头与 conformal calibration

默认用 `training.seeds=[1,2,3,4,5]` 训练 5 个独立初始化的模型。连续辅助任务
拥有各自的 aleatoric 头。CQR 与 Gaussian 都可按预测硬度分组做 Mondrian
correction，因此 CQR/Gaussian 和 global/Mondrian 是可独立消融的两个因子。
`uncertainty.backend=mc_dropout` 时配置中必须只有一个 seed，硬度和辅助任务均使用
重复随机前向；`deep_ensemble` 则要求至少两个独立 seed，推理时关闭 MC dropout。
Gaussian 模式下使用总方差：

```text
mu_bar          = mean_k(mu_k)
var_aleatoric   = mean_k(sigma_k^2)
var_epistemic   = var_k(mu_k)
var_total       = var_aleatoric + var_epistemic
```

保留的 calibration partition 用有限样本 split-conformal quantile 校准
`abs(y-mu_bar)/sigma_total`。预测区间和候选排序使用
`LCB_H = mu_bar - kappa * sigma_total`，其中默认的 `kappa` 由 conformal 校准得到。
在 CQR 模式下，标准差只表示 ensemble epistemic dispersion，因此输出列名为
`epistemic_sigma_HV` 而非 `total_sigma_HV`。成员分位数平均后还会用 q50 的成员间
dispersion 向两侧展宽，再由 CQR conformal correction 校正最终覆盖率。
连续任务按任务独立做 normalized-residual conformal。`P_glass` 单独使用
isotonic/Platt，报告 ECE 和 Brier，且硬约束使用分箱 Wilson 单侧下界。校准标签或
正负类样本不足时显式标记 `unavailable`，该任务不得进入 robust Pareto。
`P_glass` 若要用于反向设计，calibration partition 中必须是二值 0/1 标签，且默认
至少有 20 个标签、5 个正例和 5 个负例。首轮数据不满足时，保持这些门槛并把
`design.objective_weights.P_glass` 设为 0，同时移除 P_glass 硬约束；不会静默使用未校准概率。

## 多目标反向设计

候选表同时保留硬度 CQR/LCB、校准后 `P_glass` 单侧下界、`Delta_Tx`
和 `Dc` 的校准下界。只有通过数据支持域、novelty、不确定性和用户硬约束的
候选才进入 Pareto front。加权分数仅用于展示排序，不替代非支配判定。
每个待精修候选分配一组随机 Dirichlet/Chebyshev 权重，从多个方向追踪非凸 Pareto front。
精修的前向目标与排序使用同一组校准鲁棒值：硬度使用 Mondrian CQR/LCB，
`P_glass` 使用 isotonic+Wilson 下界，连续任务使用校准 LCB。isotonic/Wilson
的不可导前向值通过 Platt straight-through surrogate 传播梯度。硬约束在精修中有显式
违约惩罚，并为每个候选保留整个迭代过程中目标最好的可行 latent。

逆向设计的 GMM、候选采样与梯度搜索只作用于 `z_chemical`。指定的 global state 通过
`z_context` 固定条件化硬度预测，从而区分“寻找新化学成分”和“选择实验条件”。

逆向设计时通过配置指定固定工艺条件：

```json
{
  "design": {
    "design_load": 0.5,
    "process_conditions": {
      "synthesis_method": "arc_melting",
      "D_cast": 2.0,
      "R_cool": 100.0,
      "T_anneal": 0.0,
      "t_anneal": 0.0,
      "sample_type": "bulk_rod"
    }
  }
}
```

没有提供的连续条件使用训练中位数并设置 missing flag；没有提供的类别条件使用 unknown ID。

混合焓使用独立 CSV，格式见 `data/mixing_enthalpy_template.csv`：

```text
element_i,element_j,mixing_enthalpy
B,Nb,...
B,W,...
```

在配置中设置 `data.mixing_enthalpy_path`。每个无序元素对只需一行，程序自动生成对称
矩阵。默认要求当前元素词表的全部非对角元素对都有数值；缺失、冲突或非有限值会直接
报错。未配置文件时混合焓通道为零，仅用于流程调试。

描述符 CSV 的第一列默认命名为 `element`，并包含：

```text
atomic_radius, metallic_radius, electronegativity, valence_electrons,
vec, melting_point, cohesive_energy, elastic_modulus, density,
electron_affinity, period, group
```

在 `configs/paper_baseline.json` 中设置 `data.descriptor_path`。描述符会按元素词表对齐并在
元素维度上标准化；缺失元素或非数值会直接报错，避免静默填补产生错误物理信息。

mat2vec 可通过 `model.mat2vec_path` 指定，支持：

- CSV：`element` 加任意数量 embedding 列；
- NPZ：`elements` 和 `vectors` 两个数组；
- gensim 模型：需要安装 `python -m pip install -e '.[mat2vec]'`。

未指定 mat2vec 文件时使用可训练的随机 embedding，便于先验证流程；正式实验应提供
预训练 mat2vec 文件。padding embedding 永远为零。

## 安装与运行

```bash
uv sync --python 3.12 --extra dev
uv run python -m VIBANN.cli inspect-data --data data/H_v_dataset.csv --config configs/paper_baseline.json
uv run python -m VIBANN.cli train --data data/H_v_dataset.csv --output outputs/baseline_ensemble \
  --config configs/paper_baseline.json
uv run python -m VIBANN.cli predict --data data/new_compositions.csv \
  --model outputs/baseline_ensemble --output outputs/new_predictions.csv
uv run python -m VIBANN.cli inverse-design --data data/H_v_dataset.csv \
  --model outputs/baseline_ensemble --output outputs/candidates.csv \
  --refined-output outputs/refined_candidates.csv
```

消融实验由 `configs/ablations/manifest.json` 定义，每个实验独立训练与校准：

```bash
uv run python scripts/run_ablations.py --data data/H_v_dataset.csv --output outputs/ablations
```

可先加 `--dry-run` 只生成 resolved config。默认 CQR 中，`hardness_q50` 由 pinball(0.5)
学习条件中位数，tail-aware 点估计则结构化为
`q50 + sigmoid(g) * (q95 - q50)`。门控 `g` 不依赖载荷，因此点曲线在所有正载荷下
都位于 q50–q95 内，并继承共享 exponent 的正值、单调和不交叉结构。
tail-aware 损失只更新门控，不向 q50/q95 或共享表示回传，避免通过抬高或拉宽分位数带
来降低点损失。上界由 `model.hardness_point_upper_quantile` 配置，且不得高于当前 CQR 区间上分位数。
当前矩阵包含 CQR/Gaussian × global/Mondrian
的双因子组合、element-token Transformer/MLP、VIB/deterministic latent、
factorized/single latent、sparse-simplex/softmax decoder、deep-ensemble/MC-dropout、无物理边、
无 process context、无 disentangle、单任务、无 family-frequency weighting 和
global/Mondrian conformal、无 tail-aware hardness loss 消融。
其中 single-latent 是预测消融；因为它将成分与工艺合并到一个 latent，不满足只在
chemical latent 上反向设计的前提，因此 inverse-design 会明确拒绝该消融模型。
每个运行的 `evaluation_context.json` 记录 encoder/latent/decoder/UQ 后端、成员数、MC passes
以及每成员参数量，便于区分结构效果与模型容量/计算预算差异。

外推评估使用独立运行器：

```bash
uv run python scripts/run_external_validation.py --data data/H_v_dataset.csv \
  --output outputs/external_validation --families B,Fe,Nb --base-elements Zr \
  --process synthesis_method=arc_melting --temporal-cutoffs 2020
```

OOD test 会按 source/composition 连通组整体留出，但指标只在真正命中指定
family/base/process/time 条件的行上计算。OOD coverage 仅报告 empirical coverage，
不宣称满足 exchangeability 下的 finite-sample conformal guarantee。

若要修改默认参数，先生成或手写 JSON 配置，然后使用 `--config config.json`。默认参数与
默认训练参数为 chemical/context latent 16/4、dropout 0.33、4 个 Transformer heads、
batch size 16、学习率 1e-4、最多 1000 epochs。

## 防泄漏约束

- scaler 和 family weight 只从训练集拟合；
- early stopping 只使用 validation；
- ensemble conformal 校准只使用 calibration；
- 同一成分和同一 `source_id` 的连通数据不会跨 partition；
- 最终指标只在 test 上计算；
- 逆向设计阈值不读取 test；
- 解码器的稀疏 simplex 输出在梯度优化和最终评估中保持一致。
- 逆向设计 GMM 与 novelty threshold 只使用去重后的唯一成分。
