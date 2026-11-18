# BioD2Deep 当前可用于论文的结果表格、意义与论文结果部分草稿

> **版本定位**：截至 Stage 39A  
> **模型状态**：最终架构已冻结（Compact Two-Expert Adaptive BioD2Deep）  
> **用途**：论文 Results / Main Tables / Supplementary Tables 的统一整理稿  
> **注意**：下文将“主论文建议展示”和“补充材料建议展示”分开。部分开发阶段单 seed 结果仅用于支持架构选择，不建议与最终 multi-seed 主结果混用。

---

# 1. 当前论文主线

BioD2Deep 的最终研究问题可以概括为：

> **D2Deep 已经能够建模突变诱导的全局上位效应和进化/共进化背景，但单一全局表示并未显式组织突变本身、局部进化、结构可靠性和区域上下文。BioD2Deep 通过轻量、受限的生物上下文残差，对 D2Deep 进行多尺度补充，而不是替代原模型。**

最终信息层次：

\[
\text{Global Epistasis}
+
\text{Physicochemical Perturbation}
+
\text{Local Evolution}
+
\text{Structural Context}
+
\text{Regional Context}
\]

最终架构：

\[
\boxed{
\text{D2Deep}
+
\text{PhysChem}
+
\text{Local Evolution}
+
\text{Reliability-aware Structure}
+
\text{No-Pairwise Core Refiner}
+
\text{Evolution Semantic Expert}
+
\text{Regional Context Expert}
+
\text{Adaptive 2-way Gate}
}
\]

最终残差形式：

\[
z_{\text{BioD2Deep}}
=
z_{\text{D2Deep}}
+
0.2\tanh\left(
r_{\text{core}}
+
\delta_{\text{semantic}}
\right)
\]

其中：

\[
r_{\text{core}}
=
r_{\text{phys}}
+
r_{\text{evo}}
+
r_{\text{struct}}
+
\delta_{\text{core}}
\]

---

# 2. 论文中建议保留的表格总览

| 建议编号 | 表格主题 | 建议位置 | 论文作用 |
|---|---|---|---|
| Table 1 | BioD2Deep 多尺度生物信息与字段 | Main Methods / Results 前 | 解释模型使用了哪些显式生物信息 |
| Table 2 | 三协议最终 5-seed 主结果 | **Main Results** | 核心性能证据 |
| Table 3 | 三协议 paired delta + win counts | **Main Results** | 证明提升跨 seed 稳定 |
| Table 4 | Bootstrap 95% CI | **Main Results** | 统计不确定性与可信区间 |
| Table 5 | 语义模块消融 | Main / Supplementary | 说明 Evolution / Region / Structure 的功能差异 |
| Table 6 | Pairwise vs No-Pairwise fusion | Supplementary | 证明显式乘法交互没有必要 |
| Table 7 | Compact 2-Expert 架构压缩 | Main / Supplementary | 证明最终架构更轻、更稳定 |
| Table 8 | PhysChem 多协议结果 | Supplementary / Early ablation | 证明理化扰动是稳定基础增益 |
| Table 9 | Local Evolution + Structure incremental results | Supplementary | 展示模块逐步贡献 |
| Table 10 | Threshold decision diagnostics | Supplementary | 解释模型不是大幅改写 D2Deep，而是保守修正 |
| Table 11 | Extended Structure negative-result validation | Supplementary | 证明最终没有强行保留无效冗余字段 |
| Table 12 | Stage 35B semantic vs matched capacity | Supplementary | 证明部分增益来自语义字段而非单纯容量 |

---

# 3. Table 1 — BioD2Deep 多尺度生物信息与字段

## 表格

| Biological level | Information type | Fields / representation | Role in model | Biological interpretation |
|---|---|---|---|---|
| Global | Global epistatic representation | D2Deep official 2200D | Backbone | 突变在全蛋白进化/共进化背景中的整体扰动 |
| Mutation | Physicochemical perturbation | WT / MUT / Δ × 5 properties = 15D | Additive residual | 描述突变本身的空间、电性、疏水性和体积变化 |
| Mutation | Mutation-specific evolution | `gemme_variant_score` | Local evolution | 描述具体氨基酸替换的进化可接受性 |
| Residue | Residue sensitivity | `gemme_mean` | Local evolution | 描述该残基位置整体是否受进化约束 |
| Reliability | Evolution reliability | `local_confidence` | Context/reliability | 表示局部 GEMME 证据可靠性，而非有害性 |
| Structure | Burial environment | `burial_weight` | Structure core | 表示突变位点的 buried / exposed 结构环境 |
| Reliability | Structure reliability | `pLDDT` | Reliability multiplier | 控制模型对结构信息的信任程度 |
| Evolution semantics | Mutation/residue semantic state | `variant_class`, `residue_class` | Evolution semantic expert | 将连续进化信号进一步组织为可解释语义类别 |
| Region | Regional evolutionary context | `gemme_segment_mean`, `gemme_segment_state` | Regional expert | 描述突变周围区域整体进化约束 |
| Region | Regional structural context | `plddt_segment_mean`, `plddt_segment_state` | Regional expert | 描述突变周围区域整体结构可靠性 |
| QC / interpretation | Extended structure fields | `rsa_raw`, `rsa_x_gemme`, `aligned`, `structure_weight_from_output` | QC / case study | 最终不作为主预测分支，用于结构解释、可靠性与病例分析 |
| Mapping / traceability | Identifier fields | `proteocast_uniprot`, `mapping_source`, `proteocast_position`, `proteocast_mutation_key`, `pdb_pos` | QC only | 数据映射、追踪与可视化，不作为 predictor，避免 shortcut / leakage |

## 表格意义

该表不是性能表，但非常建议放论文 Methods 或主文前部。它体现的不是“字段多”，而是：

\[
\boxed{
\text{不同字段位于不同生物尺度，并承担不同模型角色}
}
\]

尤其需要强调：

- `pLDDT` 和 `local_confidence` 是 **reliability**，不是 pathogenicity；
- identifier / mapping 字段不进入模型；
- Extended Structure 字段经过实验证明不适合作为最终预测分支，因此保留为 QC / interpretation。

---

# 4. Table 2 — 最终 BioD2Deep 三协议 5-seed 主结果

## 表格

| Protocol | Model | AUROC | AUPRC | F1 | MCC | Accuracy | Precision | Recall | Specificity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Row-stratified | D2Deep | 0.7645 ± 0.0070 | 0.7524 ± 0.0052 | 0.6253 ± 0.0139 | 0.4492 ± 0.0091 | 0.7244 ± 0.0051 | 0.7990 ± 0.0126 | 0.5142 ± 0.0225 | 0.8948 ± 0.0120 |
| Row-stratified | **BioD2Deep** | **0.7752 ± 0.0042** | **0.7592 ± 0.0037** | **0.6423 ± 0.0148** | **0.4627 ± 0.0167** | **0.7319 ± 0.0082** | 0.7977 ± 0.0110 | **0.5378 ± 0.0195** | 0.8893 ± 0.0079 |
| Mutation-grouped | D2Deep | 0.7449 ± 0.0057 | 0.7462 ± 0.0054 | 0.5897 ± 0.0123 | 0.4015 ± 0.0209 | 0.7021 ± 0.0083 | 0.7691 ± 0.0308 | 0.4791 ± 0.0221 | 0.8825 ± 0.0244 |
| Mutation-grouped | **BioD2Deep** | **0.7644 ± 0.0055** | **0.7568 ± 0.0051** | **0.6019 ± 0.0092** | **0.4086 ± 0.0222** | **0.7063 ± 0.0090** | 0.7656 ± 0.0302 | **0.4966 ± 0.0172** | 0.8760 ± 0.0245 |
| Canonical-grouped | D2Deep | 0.7221 ± 0.0081 | 0.7099 ± 0.0113 | 0.5491 ± 0.0278 | 0.3721 ± 0.0135 | 0.6864 ± 0.0081 | 0.7688 ± 0.0176 | 0.4284 ± 0.0369 | 0.8951 ± 0.0173 |
| Canonical-grouped | **BioD2Deep** | **0.7277 ± 0.0072** | **0.7129 ± 0.0112** | **0.5648 ± 0.0256** | **0.3750 ± 0.0147** | **0.6894 ± 0.0079** | 0.7565 ± 0.0212 | **0.4520 ± 0.0363** | 0.8814 ± 0.0202 |

## 表格说明

三种 protocol 形成逐渐严格的泛化梯度：

\[
\text{row-level}
\rightarrow
\text{unseen mutation}
\rightarrow
\text{unseen protein}
\]

最重要的结果：

- AUROC 平均值在 3/3 协议提高；
- AUPRC 平均值在 3/3 协议提高；
- F1 平均值在 3/3 协议提高；
- MCC 平均值在 3/3 协议提高；
- Accuracy 平均值在 3/3 协议提高；
- Recall 平均值在 3/3 协议提高；
- Precision / Specificity 在严格协议下出现 sensitivity-oriented trade-off。

Mutation-grouped 是当前最强的主结果：

\[
\Delta AUROC \approx +0.0195
\]

Canonical-grouped 虽然增益更小，但说明未见蛋白情况下仍然存在 AUPRC / F1 / Recall 增益。

---

# 5. Table 3 — 三协议 paired delta 与 seed win counts

## 平均 paired delta

| Protocol | ΔLoss | ΔAUROC | ΔAUPRC | ΔF1 | ΔMCC | ΔAccuracy | ΔPrecision | ΔRecall | ΔSpecificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Row | **−0.00939** | **+0.01069** | **+0.00679** | **+0.01698** | **+0.01352** | **+0.00756** | −0.00135 | **+0.02365** | −0.00548 |
| Mutation | **−0.01212** | **+0.01953** | **+0.01056** | **+0.01223** | **+0.00715** | **+0.00423** | −0.00348 | **+0.01757** | −0.00656 |
| Canonical | **−0.00835** | **+0.00555** | **+0.00296** | **+0.01572** | **+0.00294** | **+0.00302** | −0.01229 | **+0.02365** | −0.01366 |

## Seed win counts

| Protocol | Loss | AUROC | AUPRC | F1 | MCC | Accuracy | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Row | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** | **5/5** |
| Mutation | **5/5** | **5/5** | **5/5** | **5/5** | 4/5 | 4/5 (+1 tie) | **5/5** |
| Canonical | **5/5** | **5/5** | **5/5** | **5/5** | 3/5 | 3/5 | **5/5** |

## 表格意义

该表比单纯 mean ± SD 更能回答：

> **提升是否来自少数幸运 seed？**

答案非常清楚：

\[
\boxed{
Loss,\ AUROC,\ AUPRC,\ F1,\ Recall
\text{ 在全部三协议均为 5/5 seeds 改善}
}
\]

这可以作为论文中“robustness across initialization”的重要证据。

---

# 6. Table 4 — Paired cluster bootstrap 95% CI

## 主指标

| Protocol | Metric | Mean Δ | 95% Bootstrap CI | Interpretation |
|---|---|---:|---|---|
| Row | BCE loss | −0.0095 | **[−0.0147, −0.0043]** | 稳定降低 |
| Row | AUROC | +0.0107 | **[+0.0022, +0.0189]** | 稳定提高 |
| Row | AUPRC | +0.0068 | **[+0.0023, +0.0114]** | 稳定提高 |
| Row | F1 | +0.0171 | **[+0.0079, +0.0269]** | 稳定提高 |
| Row | MCC | +0.0137 | **[+0.0005, +0.0265]** | 稳定提高 |
| Row | Recall | +0.0237 | **[+0.0135, +0.0349]** | 稳定提高 |
| Mutation | BCE loss | −0.0121 | **[−0.0175, −0.0068]** | 稳定降低 |
| Mutation | AUROC | +0.0195 | **[+0.0108, +0.0282]** | 稳定提高 |
| Mutation | AUPRC | +0.0105 | **[+0.0058, +0.0152]** | 稳定提高 |
| Mutation | F1 | +0.0122 | **[+0.0022, +0.0226]** | 稳定提高 |
| Mutation | MCC | +0.0072 | [−0.0095, +0.0235] | 平均为正，但 CI 跨 0 |
| Mutation | Recall | +0.0175 | **[+0.0073, +0.0285]** | 稳定提高 |
| Canonical | BCE loss | −0.0082 | **[−0.0138, −0.0026]** | 稳定降低 |
| Canonical | AUROC | +0.0056 | [−0.0006, +0.0120] | 正向趋势，但 CI 略跨 0 |
| Canonical | AUPRC | +0.0030 | **[+0.0001, +0.0062]** | 稳定提高 |
| Canonical | F1 | +0.0160 | **[+0.0066, +0.0285]** | 稳定提高 |
| Canonical | MCC | +0.0031 | [−0.0078, +0.0147] | 平均为正，但 CI 跨 0 |
| Canonical | Recall | +0.0238 | **[+0.0129, +0.0371]** | 稳定提高 |

## Sensitivity–specificity trade-off

| Protocol | ΔPrecision 95% CI | ΔSpecificity 95% CI | 结论 |
|---|---|---|---|
| Row | [−0.0125, +0.0087] | [−0.0125, +0.0011] | 无明确稳定下降 |
| Mutation | [−0.0195, +0.0122] | [−0.0175, +0.0043] | 无明确稳定下降 |
| Canonical | **[−0.0248, −0.0020]** | **[−0.0217, −0.0069]** | unseen-protein 下存在明确 sensitivity-oriented trade-off |

## 表格意义

这是论文统计证据最重要的一张表。

推荐主结论：

\[
\boxed{
\text{BCE loss, AUPRC, F1, Recall 在 3/3 协议的 95% CI 均支持改善}
}
\]

AUROC：

- Row：支持；
- Mutation：支持；
- Canonical：正向趋势，但 CI 略跨 0。

因此论文不应写“所有协议 AUROC 均显著提高”，而应写：

> **AUROC gains were robust under row- and mutation-level generalization, while unseen-protein AUROC showed a positive trend with a confidence interval slightly overlapping zero.**

---

# 7. Table 5 — Semantic module-level ablation

## 表格

| Variant | Loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Full | 0.576455 | 0.764220 | 0.754951 | 0.612903 | 0.414028 |
| **w/o PhysChem** | 0.584535 | 0.748685 | 0.748141 | 0.614770 | 0.409630 |
| **w/o Evolution** | 0.578525 | 0.760915 | 0.752380 | 0.611670 | 0.410490 |
| **w/o Structure** | 0.577237 | 0.763823 | 0.753711 | 0.607287 | 0.407879 |
| **w/o Pairwise interactions** | **0.575799** | 0.764155 | **0.755504** | **0.615694** | **0.417097** |

## 表格意义

这张表支持三个结论：

### 1. PhysChem 是最强独立模块

去掉 PhysChem 后 AUROC：

\[
0.764220 \rightarrow 0.748685
\]

因此理化扰动是最稳定、最强的显式补充信息。

### 2. Evolution 是稳定但较小的独立贡献

去掉 Evolution：

- AUROC ↓
- AUPRC ↓
- F1 ↓
- MCC ↓

说明局部进化信号对 D2Deep 全局表征具有互补性。

### 3. Structure 的主要作用体现在 threshold metrics

去掉 Structure 后：

\[
F1,\ MCC
\]

明显下降，说明结构上下文更偏向 decision refinement，而不是大幅改变 ranking。

### 4. 显式 pairwise product 不需要

`w/o Pairwise` 反而得到更好的：

- loss
- AUPRC
- F1
- MCC

因此最终保留 No-Pairwise nonlinear refiner。

---

# 8. Table 6 — Pairwise vs No-Pairwise Multi-seed

## 表格

| Architecture | Loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Pairwise | 0.576715 ± 0.000215 | 0.763572 ± 0.000390 | 0.754895 ± 0.000108 | 0.615633 ± 0.001647 | 0.417902 ± 0.002799 |
| **No-Pairwise** | **0.575964 ± 0.000144** | **0.764037 ± 0.000125** | **0.755346 ± 0.000153** | **0.615694 ± 0.000000** | 0.417097 ± 0.000000 |

Win counts：

- Loss：No-Pairwise 5/5
- AUPRC：No-Pairwise 5/5
- AUROC：No-Pairwise 4/5

## 表格意义

这张表说明：

> **BioD2Deep 不依赖人工定义的 PhysChem×Evolution、PhysChem×Structure、Evolution×Structure 乘法项。**

一个轻量非线性 MLP 已经能够学习跨上下文依赖，同时更稳定、更简单。

这有助于强化：

\[
\boxed{
\text{nonlinear context fusion}
\neq
\text{manual pairwise products}
}
\]

---

# 9. Table 7 — Compact 2-Expert Architecture Freeze

## 表格

| Variant | Experts | Params | Loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full 3-Expert Adaptive | 3 | 402 | 0.575351 ± 0.000181 | 0.764559 ± 0.000205 | 0.755895 ± 0.000109 | 0.616687 ± 0.000555 | 0.419935 ± 0.001586 |
| Masked 3-Expert Adaptive | 3 | 402 | 0.575310 ± 0.000148 | 0.764626 ± 0.000171 | 0.755938 ± 0.000133 | 0.616439 ± 0.000680 | 0.419226 ± 0.001943 |
| **Compact 2-Expert Adaptive** | **2** | **292** | **0.574940 ± 0.000341** | **0.765132 ± 0.000605** | 0.756137 ± 0.000217 | 0.616191 ± 0.000680 | 0.418516 ± 0.001943 |
| Compact 2-Expert Equal | 2 | 292 | 0.575030 ± 0.000126 | 0.764836 ± 0.000156 | 0.756129 ± 0.000210 | 0.615942 ± 0.000555 | 0.417807 ± 0.001586 |
| Compact Capacity Control | 2 | 292 | 0.575157 ± 0.000003 | 0.764463 ± 0.000011 | **0.756273 ± 0.000007** | 0.615694 | 0.417097 |

## 表格意义

### Compact 2-Expert vs Masked 3-Expert

- Loss：5/5 Compact 胜
- AUROC：5/5 Compact 胜
- AUPRC：4/5 Compact 胜
- 参数量：402 → 292

因此第三个没有独立结构语义输入的 capacity-only expert 没有必要。

最终只保留：

\[
\boxed{
\text{Evolution Semantic Expert}
+
\text{Regional Context Expert}
}
\]

### Adaptive vs Equal Gate

平均结果 Adaptive 略优，但 seed-wise 优势并非绝对。

因此正确表述是：

> Adaptive gating provides a modest average benefit while enabling mutation-specific context weighting.

不应写成“Adaptive Gate 显著优于固定融合”。

---

# 10. Table 8 — Stable PhysChem 三协议初始验证

## 表格

| Protocol | Metric | D2Deep | BioPhys | Δ |
|---|---|---:|---:|---:|
| Row | AUROC | 0.757992 | 0.766841 | **+0.008849** |
| Row | AUPRC | 0.750927 | 0.756637 | **+0.005709** |
| Row | F1 | 0.608879 | 0.629630 | **+0.020750** |
| Row | MCC | 0.444796 | 0.456561 | **+0.011765** |
| Mutation | AUROC | 0.746783 | 0.757029 | **+0.010246** |
| Mutation | AUPRC | 0.745914 | 0.750295 | **+0.004381** |
| Mutation | F1 | 0.610101 | 0.610778 | +0.000677 |
| Mutation | MCC | 0.410955 | 0.403059 | −0.007896 |
| Canonical | AUROC | 0.726541 | 0.731599 | **+0.005058** |
| Canonical | AUPRC | 0.717179 | 0.719829 | **+0.002649** |
| Canonical | F1 | 0.573222 | 0.582645 | **+0.009423** |
| Canonical | MCC | 0.378499 | 0.383635 | **+0.005136** |

## 表格意义

PhysChem 在三协议：

\[
\boxed{
AUROC:3/3\uparrow,\quad
AUPRC:3/3\uparrow
}
\]

因此它不是针对某一 split 的偶然增强，而是一个稳定的基础模块。

这张表建议放 Supplementary，主文中只引用一句：

> Explicit physicochemical perturbation consistently improved ranking across all three development protocols and was therefore retained as the first biological-context module.

---

# 11. Table 9 — Local Evolution 与 Structure 的逐步增益

## Mutation-grouped seed45 incremental results

| Model stage | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|
| D2Deep | 0.746783 | 0.745914 | 0.610101 | 0.410955 |
| BioPhys | 0.757029 | 0.750295 | 0.610778 | 0.403059 |
| + Local Evolution | 0.759438 | 0.751576 | 0.613546 | 0.406148 |
| + StructureV2 | **0.759604** | **0.752072** | **0.616302** | **0.409234** |

## 表格意义

这张表用来解释“模块不是一次性堆上去的”。

### Local Evolution

相对 BioPhys：

- AUROC +0.002409
- AUPRC +0.001281
- F1 +0.002768
- MCC +0.003089

说明 mutation-specific / residue-level evolutionary constraint 提供额外补充。

### StructureV2

相对 Local Evolution：

- AUROC +0.000166
- AUPRC +0.000496
- F1 +0.002756
- MCC +0.003086

说明结构模块对 threshold classification 的影响比 ranking 更明显。

---

# 12. Table 10 — Mutation-level decision diagnostics

## D2Deep → Interaction candidate

在 662 个 mutation-grouped validation 样本上：

| Transition | Count |
|---|---:|
| Unchanged | 641 (96.83%) |
| FN → TP | 4 |
| FP → TN | 8 |
| TN → FP | 7 |
| TP → FN | 2 |
| Changed | 21 (3.17%) |
| Rescued | 12 |
| Harmed | 9 |
| Net threshold gain | +3 |

Probability-level directional improvement：

- improved: 427 / 662 = **64.50%**
- worsened: 235 / 662 = 35.50%
- mean directional score: +0.006852

## 表格意义

这张表证明：

\[
\boxed{
\text{BioD2Deep 是 bounded refinement，而不是重新覆盖 D2Deep}
}
\]

阈值决策只有约 3.17% 样本改变，但 64.5% 样本在概率方向上得到更有利的修正。

这非常适合补充“why residual?”这一设计动机。

---

# 13. Table 11 — Extended Structure negative-result validation

## Stage 36B

所有 reliability-aware Extended Structure 变体：

| Variant | Best epoch | AUROC | AUPRC | F1 | MCC | Learned correction |
|---|---:|---:|---:|---:|---:|---|
| Interaction + aligned×weight | **0** | 0.764755 | 0.756041 | 0.616935 | 0.420645 | 0 |
| RSA + interaction + reliability | **0** | 0.764755 | 0.756041 | 0.616935 | 0.420645 | 0 |
| Interaction + aligned only | **0** | 0.764755 | 0.756041 | 0.616935 | 0.420645 | 0 |
| Interaction + weight only | **0** | 0.764755 | 0.756041 | 0.616935 | 0.420645 | 0 |
| Ungated interaction | **0** | 0.764755 | 0.756041 | 0.616935 | 0.420645 | 0 |

## 表格意义

这是一个很好的“负结果但合理”的补充实验。

它支持：

> `rsa_raw`, `rsa_x_gemme`, `aligned`, `structure_weight_from_output` 并不提供独立于 Structure Core 的额外 predictive value，因此最终不强行加入模型。

这能够增强论文可信度，说明我们不是“字段越多越好”。

---

# 14. Table 12 — Semantic Expert vs matched capacity control

## 5-seed Stage 35B

| Model | Loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| Semantic Expert Fusion | 0.575351 ± 0.000181 | **0.764559 ± 0.000205** | 0.755895 ± 0.000109 | **0.616687 ± 0.000555** | **0.419935 ± 0.001586** |
| Matched Capacity Control | **0.575160 ± 0.000002** | 0.764461 ± 0.000027 | **0.756270 ± 0.000016** | 0.615694 | 0.417097 |

Win counts：

- AUROC：Semantic 3/5
- F1：Semantic 4/5
- MCC：Semantic 4/5
- Accuracy：Semantic 4/5
- Precision：Semantic 4/5
- Specificity：Semantic 4/5
- AUPRC：Capacity 5/5
- Loss：Capacity 4/5

## 表格意义

该结果不能被描述为“semantic fields 全面优于 capacity”。

更准确的是：

\[
\boxed{
\text{semantic context 更偏向 decision-boundary refinement}
}
\]

而额外网络容量更容易改善 BCE / AUPRC。

这也是后续我们继续做 compact semantic architecture 的原因。

---

# 15. 推荐的论文主表 vs 补充表配置

## 主文建议

### Main Table 1
**Multi-scale biological context design**

即本文 Table 1。

### Main Table 2
**Final 5-seed three-protocol performance**

即本文 Table 2。

### Main Table 3
**Paired bootstrap confidence intervals**

即本文 Table 4，可只保留：

- AUROC
- AUPRC
- F1
- MCC
- Recall

### Main Table 4 或主图中的小表
**Compact architecture / module ablation**

建议合并 Table 5 + Table 7 中最重要的行。

---

## Supplementary 建议

- PhysChem 三协议；
- incremental Local Evolution / Structure；
- Pairwise vs No-Pairwise；
- semantic capacity control；
- Extended Structure negative result；
- threshold decision changes；
- full seed-wise results；
- full bootstrap distributions。

---

# 16. 论文 Results 部分草稿

下面是一版可以直接作为论文中文初稿继续修改的结果部分。

---

## 3.1 显式理化扰动为 D2Deep 提供稳定互补信息

为评估突变本身的显式生化变化是否能够补充 D2Deep 的全局上位效应表示，我们首先引入由五类氨基酸理化性质构成的 15 维 WT/MUT/Δ 表征。该轻量残差模块在 row-stratified、mutation-grouped 和 canonical-grouped 三种开发协议下均提高了 AUROC 和 AUPRC，其中 AUROC 分别提升 0.0088、0.0102 和 0.0051。该结果表明，突变诱导的体积、疏水性、极化率、空间位阻和等电点变化包含了 D2Deep 全局表示之外的稳定互补信号。因此，我们将 PhysChem 作为 BioD2Deep 的基础生物上下文模块，并在后续模块设计中保持其冻结。

---

## 3.2 局部进化约束与可靠性感知结构信息进一步改善突变判别

在 PhysChem 基础上，我们进一步引入 mutation-specific GEMME score、residue-level GEMME mean 和 local confidence，以描述具体替换与残基位置的局部进化约束。与 BioPhys 基线相比，Local Evolution 模块在 mutation-grouped 开发设置下将 AUROC 从 0.7570 提高到 0.7594，同时改善 AUPRC、F1 和 MCC，说明局部进化约束能够补充 D2Deep 已有的全局进化/共进化表征。

结构信息最初被直接作为预测特征使用时收益有限，因此我们进一步区分“结构状态”和“结构可靠性”。最终 StructureV2 使用 burial weight 描述突变位点的埋藏环境，并将 pLDDT 作为结构可靠性乘子，而非直接的有害性信号。该设计相对 Local Evolution 基线进一步提高 F1 和 MCC，支持了一个重要原则：结构置信度应决定模型对结构证据的信任程度，而不应被解释为突变效应本身。

---

## 3.3 非线性上下文融合优于人工定义的成对交互项

为整合理化、局部进化与结构上下文，我们比较了显式 pairwise interaction 和不含人工乘法项的轻量非线性 refiner。在五个随机初始化下，No-Pairwise 模型在 validation loss 和 AUPRC 上均获得 5/5 胜，在 AUROC 上获得 4/5 胜，同时保持稳定的 F1 和 MCC。该结果说明，BioD2Deep 的跨上下文依赖并不需要显式构造 PhysChem×Evolution、PhysChem×Structure 或 Evolution×Structure 项；一个轻量非线性映射已经足以学习这些依赖。基于更低的损失、更好的稳定性与更简单的结构，我们最终采用 No-Pairwise Core Refiner。

---

## 3.4 进化语义与区域上下文承担不同的功能角色

在核心残差之上，我们进一步研究了高层生物语义信息。Evolution Semantics 由 variant class 和 residue class 构成，而 Regional Context 则整合区域级 GEMME 和 pLDDT 的 mean/state 表征。模块消融显示，去除 Evolution Semantics 后 F1、MCC、Precision 和 Specificity 下降，而 ranking 指标变化较小，表明其主要作用是 refinement of the decision boundary。相比之下，Regional Context 在独立 enrichment 实验中表现出更强的 ranking / probability-space signal，说明局部区域的进化和结构状态能够提供单点突变之外的高层背景。

进一步的 Semantic Expert Fusion 将两类语义信息分配给独立 expert，并通过自适应 gate 进行 mutation-specific 加权。尽管最初的三专家模型包含 Extended Structure Expert，但后续消融和 reliability-aware reassignment 均未发现其独立收益。因此，我们最终删除这一冗余专家，仅保留 Evolution Semantic Expert 与 Regional Context Expert。

---

## 3.5 Compact Two-Expert 架构在更少参数下获得更好的稳定性

在最终架构冻结前，我们比较了完整三专家、masked 三专家、真正的 Compact Two-Expert Adaptive、Equal-Gate Two-Expert 和 matched capacity control。Compact Two-Expert 将 semantic fusion 参数量从 402 降至 292，同时取得最低平均 validation loss 和最高平均 AUROC。与 masked 三专家相比，Compact 模型在 validation loss 和 AUROC 上 5/5 seeds 获胜，并在 AUPRC 上 4/5 seeds 获胜。因此，第三个仅提供额外容量而缺乏独立语义输入的 expert 并无必要。

Adaptive gate 相比固定 50/50 gate 仅表现出小幅平均优势，因此我们不将其描述为显著提升性能的核心模块。其主要价值在于允许不同 mutation 采用不同的 Evolution / Region 权重，从而保留 mutation-specific biological context selection 的可解释性。

---

## 3.6 BioD2Deep 在逐步严格的泛化协议下稳定提高突变效应预测

在架构冻结后，我们对最终 Compact BioD2Deep 进行了完整的三协议、五随机种子评估。三个协议分别对应 row-level、mutation-level 和 canonical protein-level 泛化难度。

在 row-stratified 设置下，BioD2Deep 的 AUROC 从 0.7645 ± 0.0070 提高到 0.7752 ± 0.0042，AUPRC 从 0.7524 ± 0.0052 提高到 0.7592 ± 0.0037，F1 从 0.6253 ± 0.0139 提高到 0.6423 ± 0.0148。AUROC、AUPRC、F1、MCC、Accuracy 和 Recall 均在 5/5 seeds 中优于 D2Deep。

在 mutation-grouped 设置下，BioD2Deep 获得了三种协议中最大的 ranking improvement：AUROC 从 0.7449 ± 0.0057 提高到 0.7644 ± 0.0055，平均增益为 0.0195；AUPRC 平均增益为 0.0106。AUROC、AUPRC、F1、Recall 和 validation loss 在 5/5 seeds 中均获得一致改善，说明显式多尺度生物上下文能够稳定增强对未见突变的泛化能力。

在最严格的 canonical-grouped 设置下，BioD2Deep 的 AUROC 从 0.7221 ± 0.0081 提高到 0.7277 ± 0.0072，AUPRC 从 0.7099 ± 0.0113 提高到 0.7129 ± 0.0112，F1 从 0.5491 ± 0.0278 提高到 0.5648 ± 0.0256，Recall 从 0.4284 ± 0.0369 提高到 0.4520 ± 0.0363。尽管绝对增益小于 mutation-grouped，AUROC、AUPRC、F1、Recall 和 loss 仍在所有五个随机种子中保持有利方向，说明 BioD2Deep 的增益并非仅依赖于训练蛋白的记忆。

---

## 3.7 Paired cluster bootstrap 进一步支持 BioD2Deep 的跨协议稳健性

为量化模型增益的不确定性，我们在固定验证划分上进行了 5000 次 paired cluster bootstrap。Row-stratified 以样本行为重采样单位，mutation-grouped 以 mutation 为 cluster，canonical-grouped 以 canonical protein 为 cluster，从而尽可能保持不同协议下的生物相关性结构。每个 bootstrap replicate 使用完全相同的重采样单位比较 D2Deep 与 BioD2Deep，并在五个模型随机种子上计算平均 paired delta。

在 row-stratified 设置下，BioD2Deep 的 AUROC 增益为 +0.0107，95% bootstrap CI 为 [0.0022, 0.0189]；AUPRC、F1、MCC、Accuracy 和 Recall 的置信区间同样位于有利方向。

在 mutation-grouped 设置下，AUROC 增益达到 +0.0195 [0.0108, 0.0282]，AUPRC 为 +0.0105 [0.0058, 0.0152]，F1 为 +0.0122 [0.0022, 0.0226]，Recall 为 +0.0175 [0.0073, 0.0285]。MCC 和 Accuracy 的平均变化仍为正，但置信区间跨越 0，因此我们不将其作为稳定提升进行强调。

在 canonical-grouped 设置下，AUPRC 增益为 +0.0030 [0.0001, 0.0062]，F1 为 +0.0160 [0.0066, 0.0285]，Recall 为 +0.0238 [0.0129, 0.0371]。AUROC 为 +0.0056，但 95% CI [−0.0006, 0.0120] 略微跨过 0，因此更适合描述为 positive trend rather than statistically supported improvement。值得注意的是，在这一最严格的 unseen-protein 设置下，Precision 和 Specificity 的置信区间均位于负方向，而 Recall 明显提高，提示最终模型在固定 0.5 阈值下呈现更偏向 sensitivity 的 operating point。

综合而言，BCE loss、AUPRC、F1 和 Recall 在所有三种泛化协议下均获得 bootstrap-supported improvement，构成 BioD2Deep 最稳定的跨协议证据。

---

## 3.8 BioD2Deep 的优势来自受限的概率修正，而非对 D2Deep 的完全重写

Mutation-level decision analysis 进一步显示，BioD2Deep 保留了 D2Deep 作为主预测 backbone 的基本行为。以早期最终交互候选为例，662 个 mutation-grouped validation 样本中仅 21 个（3.17%）发生阈值决策改变，其中 12 个为 rescued decisions，9 个为 harmed decisions。与此同时，427 个样本（64.5%）在概率方向上向正确标签移动。该现象与 BioD2Deep 的 bounded residual design 一致：显式生物上下文主要用于对原始 D2Deep 预测进行小幅、方向性的 refinement，而非重建一个完全独立的预测器。

---

# 17. 推荐的论文 Results 结构

可以按照下面顺序组织正文：

## 3.1 Physicochemical perturbation provides a stable biological complement
对应：
- PhysChem 三协议
- PhysChem module ablation

## 3.2 Local evolution and reliability-aware structure refine mutation decisions
对应：
- Local Evolution
- StructureV2
- confidence/reliability 设计

## 3.3 Lightweight nonlinear fusion is sufficient for cross-context integration
对应：
- Pairwise vs No-Pairwise

## 3.4 Evolution semantics and regional context contribute complementary roles
对应：
- semantic group enrichment
- expert ablation
- Region ranking role
- Evolution decision-boundary role

## 3.5 Compact two-expert fusion yields the final BioD2Deep architecture
对应：
- Stage 37A
- architecture compression
- adaptive gate

## 3.6 BioD2Deep improves prediction across increasingly stringent generalization protocols
对应：
- Stage 38B 主表

## 3.7 Paired cluster bootstrap confirms robust gains
对应：
- Stage 39A

## 3.8 Bounded residual refinement preserves the D2Deep backbone
对应：
- mutation-level diagnostics

---

# 18. 当前论文最强的结果性结论

截至目前，可以相对有把握地写：

### 结论 1

\[
\boxed{
\text{BioD2Deep 在三个协议的 5-seed 平均 AUROC、AUPRC、F1、MCC、Accuracy 和 Recall 均优于 D2Deep}
}
\]

### 结论 2

\[
\boxed{
\text{Loss、AUROC、AUPRC、F1、Recall 在三个协议中均为 5/5 seeds 有利}
}
\]

### 结论 3

\[
\boxed{
\text{BCE loss、AUPRC、F1、Recall 在 3/3 协议均获得 bootstrap-supported improvement}
}
\]

### 结论 4

Mutation-grouped 是最强 ranking evidence：

\[
\Delta AUROC
=
+0.0195
\]

\[
95\% CI=[+0.0108,+0.0282]
\]

### 结论 5

Canonical-grouped 仍然保持：

- AUPRC ↑ 且 CI > 0；
- F1 ↑ 且 CI > 0；
- Recall ↑ 且 CI > 0；

说明未见蛋白泛化仍有稳定收益。

### 结论 6

Canonical AUROC：

\[
+0.0056
\]

但 CI 略跨 0，因此只能写 positive trend。

### 结论 7

BioD2Deep 在 unseen-protein 场景下更偏向 sensitivity：

\[
Recall\uparrow,\quad
Precision/Specificity\downarrow
\]

需要透明报告，而不是隐藏。

---

# 19. 当前不建议放进主文的内容

以下内容虽然做过，但建议不要塞进主结果表：

1. 所有单 seed 的早期探索结果；
2. 每一个字段单独的 coefficient；
3. local_confidence 线性权重；
4. gate weight 当作“feature importance”；
5. 所有 Stage 编号；
6. 大量 seed45 中间 checkpoint；
7. 失败的每一个小结构尝试。

这些更适合 Supplementary / Methods development note。

特别是：

> **Gate weight ≠ causal importance，也不应直接解释为 biological importance。**

---

# 20. 下一阶段结果表预留

后续完成后还会新增两类非常值得放论文的结果：

## Final Five-Gene Downstream Table

AR / BRAF / CHEK2 / PTEN / TP53：

- D2Deep vs BioD2Deep
- AUROC / AUPRC / F1 / MCC
- multi-seed mean ± SD
- gene-specific delta

## Hierarchical Generalization Case Study

三个代表性实例：

1. Seen protein + Seen mutation
2. Seen protein + Unseen mutation
3. Unseen protein + Unseen mutation

展示：

- D2Deep probability
- BioD2Deep probability
- label
- PhysChem
- GEMME
- burial / pLDDT
- Region context
- Evolution Expert
- Region Expert
- adaptive gate
- residual correction

这两个实验会负责把“总体性能”进一步连接到“具体生物学案例”。

---

# 21. 一段可用于摘要 / Results Summary 的中文稿

BioD2Deep 在 D2Deep 全局上位效应表示的基础上，引入显式的理化扰动、局部进化约束、可靠性感知结构上下文以及区域级进化与结构语义，并通过轻量非线性残差与紧凑的双专家自适应融合进行整合。在固定架构后，我们在 row-stratified、mutation-grouped 和 canonical-grouped 三种逐步严格的泛化协议上进行了完整的五随机种子评估。BioD2Deep 在三种协议中的平均 AUROC、AUPRC、F1、MCC、Accuracy 和 Recall 均高于 D2Deep，其中 mutation-grouped 下获得最大的 AUROC 增益（+0.0195）。进一步的 5000 次 paired cluster bootstrap 表明，BCE loss、AUPRC、F1 和 Recall 在所有三种协议中的 95% 置信区间均支持有利变化。对于最严格的 unseen-protein evaluation，BioD2Deep 的 AUPRC、F1 和 Recall 仍获得 bootstrap 支持，而 AUROC 呈正向趋势但置信区间略跨 0。同时，该设置下模型表现出更高 Recall、较低 Precision 和 Specificity 的 sensitivity-oriented operating characteristic。总体而言，这些结果支持显式多尺度生物上下文能够稳定补充 D2Deep 的全局上位效应表示，尤其增强了未见突变与未见蛋白场景下的有害突变检出能力。

---

# 22. 一段可用于英文 Results Summary 的草稿

BioD2Deep augments the global epistatic representation of D2Deep with explicit physicochemical perturbation, local evolutionary constraint, reliability-aware structural context, and regional evolutionary/structural semantics. These heterogeneous biological contexts are integrated through a lightweight nonlinear residual pathway and a compact two-expert adaptive fusion module. After freezing the architecture, we evaluated BioD2Deep across row-stratified, mutation-grouped, and canonical-grouped protocols using five full-pipeline random seeds. BioD2Deep achieved higher mean AUROC, AUPRC, F1, MCC, accuracy, and recall than D2Deep across all three protocols, with the largest AUROC gain observed under mutation-grouped evaluation (+0.0195). A 5,000-replicate paired cluster bootstrap further showed bootstrap-supported improvements in BCE loss, AUPRC, F1, and recall across all protocols. Under the strict unseen-protein setting, AUPRC, F1, and recall remained supported by bootstrap confidence intervals, whereas the AUROC gain showed a positive trend with a confidence interval slightly overlapping zero. The canonical-grouped setting also exhibited a sensitivity-oriented operating-point shift, characterized by increased recall together with reduced precision and specificity. Together, these findings indicate that explicit multi-scale biological context provides a robust and complementary refinement to D2Deep rather than merely increasing model capacity.

---

# 23. 当前最建议作为论文主结果的四张表

如果主文空间有限，最终最建议保留：

### **Main Table A — Multi-scale Biological Context**
说明模型到底用了什么。

### **Main Table B — Final 5-seed Three-Protocol Performance**
论文最核心主结果。

### **Main Table C — Bootstrap Confidence Intervals**
统计可信度。

### **Main Table D — Final Architecture Ablation**
合并：
- w/o PhysChem
- w/o Evolution
- w/o Structure
- No-Pairwise
- Compact 2-Expert
- Equal Gate / Capacity Control

这样正文就已经足够完整。

其余全部放 Supplementary。

---

# 24. 当前阶段结论

截至 Stage 39A，论文主性能证据链已经包括：

\[
\boxed{
\text{Biological Module Ablation}
\rightarrow
\text{Architecture Ablation}
\rightarrow
\text{Capacity Control}
\rightarrow
\text{5-seed Robustness}
\rightarrow
\text{Three Generalization Protocols}
\rightarrow
\text{Paired Cluster Bootstrap}
}
\]

因此后续工作的重点不再是继续增加总体 benchmark，而是：

\[
\boxed{
\text{Five-Gene Downstream}
+
\text{Hierarchical Generalization Case Study}
+
\text{Paper Figures}
}
\]

这会把“模型有效”进一步推进到“模型在具体生物场景中为什么有效”。
