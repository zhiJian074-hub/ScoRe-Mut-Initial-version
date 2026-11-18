# BioD2Deep / D2Deep-PLUS 项目交接 README
**更新时间：2026-09-08**
**用途：在新对话中无缝继续当前科研项目，不需要从头解释。**

---

# 0. 一句话总目标

当前项目目标不是简单“给 D2Deep 堆特征”，而是：

> **构建一个多尺度 biological-context-aware 的突变效应预测框架 BioD2Deep，并使其在多个内部/外部测试场景中相对于 D2Deep 获得稳定、可解释、可复现的提升，尤其关注 AUROC、AUPRC、F1、MCC 的协同改善。**

核心研究思想：

\[
\boxed{
Global\ Epistasis
+
Physicochemical\ Perturbation
+
Local\ Evolution
+
Structural\ Context
+
Regional\ Context
}
\]

论文主线已经从“Feature Augmentation”升级为：

\[
\boxed{\textbf{Selective Biological Context Correction}}
\]

也就是：

> D2Deep 提供 global epistatic mutation effect；BioD2Deep 提供 explicit physicochemical / evolutionary / structural / regional context；新增的 gate 决定“何时、以及多少程度地让 biological context 修正 D2Deep”。

---

# 1. 研究对象与 baseline

## 1.1 D2Deep baseline

论文：
**Combining evolution and protein language models for an interpretable cancer driver mutation prediction with D2Deep**
Tzavella et al., bioRxiv, Oct 29, 2024.

D2Deep 已经包含 evolutionary information，不能在论文里写“D2Deep 没有进化信息”。

正确表述：

> D2Deep captures global mutation-induced epistatic/evolutionary perturbations through MSA + ProtT5 + GMM-derived representations.

BioD2Deep 增加的是：

- explicit physicochemical perturbation
- local evolutionary constraint
- structure reliability/context
- residue/region semantic context

推荐表述：

> D2Deep captures the global epistatic perturbation induced by a mutation, while BioD2Deep complements this representation with explicit physicochemical changes and mutation-, residue-, structure-, and region-level contexts derived from ProteoCast.

---

# 2. 冻结数据资产

项目根目录：

```text
pythonProject/
```

主要结构：

```text
D2DeepPlus/
├── data/raw/d2deep/
├── data/raw/prositehunter/
├── data/raw/proteocast/
├── data/interim/
├── data/processed/
├── data/features/d2deep/
├── outputs/
├── scripts/
├── svg/
└── src/data/
```

## 2.1 冻结 training pool

```text
data/processed/training/d2deep_training_pool_2200.csv
```

- 6608 mutations
- 2956 deleterious
- 3652 benign
- 1012 genes/canonical proteins
- <=2200 aa
- 这是所有后续 biological-context preprocessing 与 internal training 的 **唯一冻结训练行集合**

不要改成 7510 enriched master 作为训练 population。

## 2.2 D2Deep official features

```text
data/features/d2deep/d2deep_official_2200.npz
```

格式：

```text
X        [6608, 2200] float32
y        [6608] int64
row_ids  [6608]
```

## 2.3 split

```text
data/processed/splits/d2deep_split_indices_seed42.npz
```

三种协议：

- row_stratified
- mutation_grouped
- canonical_grouped

当前主开发协议已经冻结为：

\[
\boxed{\textbf{canonical\_grouped}}
\]

seed42：

```text
canonical train = 5946
canonical val   = 662
```

原因：
在 internal + DRGN + Five-Gene 多轮实验里，canonical_grouped 最适合作为 BioD2Deep 主开发协议。

---

# 3. BioD2Deep 当前 feature / architecture

## 3.1 PhysChem

来源：ProSiteHunter 风格 5 个性质：

- steric_parameter
- polarizability
- volume
- hydrophobicity
- isoelectric_pt

每个性质：

```text
WT
MUT
DELTA = MUT - WT
```

共 15D。

外部数据不能重新 fit scaler，scaler 必须 train-only。

## 3.2 ProteoCast / context

使用的 context：

### Local evolution
- gemme_variant_score
- gemme_mean
- local_confidence

### Structure
- burial_weight
- pLDDT

### Semantic
- variant_class
- residue_class

### Regional
- gemme_segment_mean
- gemme_segment_state
- plddt_segment_mean
- plddt_segment_state

## 3.3 当前 frozen core

现阶段冻结架构：

\[
\boxed{\textbf{Compact Two-Expert Adaptive BioD2Deep}}
\]

基础公式：

```text
r_core =
    r_phys
    + r_evo
    + r_struct
    + delta_core
```

semantic correction：

```text
delta_semantic
```

Current BioD2Deep：

\[
z_{Bio}
=
z_D
+
0.2\tanh(r_{core}+\delta_{semantic})
\]

其中：

- D2Deep backbone frozen
- PhysChem residual frozen
- Evolution conditioner frozen
- Structure reliability conditioner frozen
- NoPairwise core refiner frozen
- Compact semantic experts frozen

---

# 4. 重要脚本

已存在的关键脚本：

```text
17a_train_original_d2deep_v2.py
23c_train_physchem_linear_residual_v3.py
27b_train_local_evolution_conditioner.py
28b_train_structure_reliability_conditioner.py
33a_compare_pairwise_fusion_multiseed.py
37a_validate_compact_semantic_architecture.py
40d_evaluate_final_five_gene_multiseed.py
41y_run_drgn_final_multiseed.py
42a_run_drgn_three_protocol_multiseed.py
43a_analyze_cross_benchmark_rescue_harm.py
43b_train_conservative_safegate.py
43c_train_rank_preserve_safegate.py
```

### 强烈注意

`40d_evaluate_final_five_gene_multiseed.py`
已经验证为 frozen downstream inference reference。

后续不要重新发明一套 external inference。

---

# 5. Five-Gene benchmark

Five-Gene benchmark：

- TP53
- BRAF
- AR
- CHEK2
- PTEN

clean 后：

```text
594 rows
```

generalization：

```text
seen_mutation = 133
unseen_mutation = 461
```

Five-Gene 上目前 canonical_grouped 的表现很好。

Stage43A / 43B / 43C 都说明：
BioD2Deep 在 Five-Gene Mutation-Unseen 上能够同时提高多个指标。

Stage43C 5-seed aggregate vs D2Deep：

```text
BCE      -0.031093
AUROC    +0.001487
AUPRC    +0.000154
F1       +0.014726
MCC      +0.023565
Recall   +0.023341
```

这是一个重要事实：

\[
\boxed{
Five\text{-}Gene\ unseen:
AUROC\uparrow,
AUPRC\uparrow,
F1\uparrow,
MCC\uparrow,
Recall\uparrow
}
\]

说明 BioD2Deep 的研究方向是成立的。

---

# 6. DRGN benchmark 冻结事实

DRGN 全集原始 eligible：

```text
3603
```

BioD2Deep strict context-ready：

```text
2578
```

其中：

```text
Mutation-Unseen = 1662
Exact-Mutation-Seen = 916
```

context-ready 涵盖：

```text
131 proteins
```

重要限制：

> DRGN strict context-ready 中没有真正 unseen-protein case。

所以论文里不能写：
“BioD2Deep demonstrates unseen-protein generalization on DRGN”。

正确写：

> context-available, known-protein mutation generalization.

主 DRGN generalization subset：

\[
\boxed{\textbf{Mutation-Unseen N=1662}}
\]

---

# 7. Stage42A — DRGN 三训练协议

完整做过：

```text
row_stratified
mutation_grouped
canonical_grouped
```

× seeds 42–46

× DRGN Full / Mutation-Unseen / Exact-Seen。

最终结论：

\[
\boxed{\textbf{canonical\_grouped 最适合 BioD2Deep}}
\]

canonical Mutation-Unseen：

```text
ΔF1      +0.017470
ΔMCC     +0.009841
ΔRecall  +0.044619
ΔAccuracy +0.000722
ΔPrecision +0.000468

ΔAUROC   -0.001147
ΔAUPRC   -0.000899
```

模式：

\[
F1/MCC/Recall \uparrow
\]

但：

\[
AUROC/AUPRC \downarrow \text{ slightly}
\]

这成为后续优化起点。

---

# 8. Stage43A — Rescue / Harm Mechanism Analysis

脚本：

```text
scripts/43a_analyze_cross_benchmark_rescue_harm.py
```

成功运行。

Mutation-level QC：

```text
DRGN      1662
Five-Gene 461
```

## 8.1 Rescue / Harm headline

DRGN unseen：

```text
rescued_mean      37.4
harmed_mean       36.2
net_rescue_mean   +1.2
FN -> TP          35.4
TN -> FP          34.8
```

Five-Gene unseen：

```text
rescued_mean      11.4
harmed_mean        0.6
net_rescue_mean  +10.8
FN -> TP          11.4
TN -> FP           0.0
```

核心诊断：

\[
\boxed{
\text{Context capability 已经存在，但 DRGN 上 Context selectivity 不够}
}
\]

也就是：
BioD2Deep 能救 FN，但也会把一些正确 TN 推成 FP。

## 8.2 SafeGate 候选变量

Stage43A ranking：

```text
gemme_segment_mean
d2deep_uncertainty
r_phys
gemme_variant_score
r_evo
abs_d2deep_logit
abs_context_total
d2deep_margin_to_threshold
r_struct
context_total
r_core
burial_weight
...
```

其中 strongest robust separation 仍然不算特别大，
所以不适合简单阈值规则，应该使用小型 learned gate。

Stage43A 决策：

\[
\boxed{\text{PASS / FREEZE as mechanism diagnosis}}
\]

---

# 9. Stage43B — Conservative SafeGate

脚本：

```text
scripts/43b_train_conservative_safegate.py
```

## 9.1 SafeGate 结构

输入 11D：

```text
z_d2
d2deep_uncertainty
r_phys
r_evo
r_struct
delta_core
delta_semantic
gemme_variant_score
gemme_segment_mean
local_confidence
plddt_01
```

网络：

```text
11 -> 16 -> 8 -> 1 -> sigmoid
```

最终：

\[
z_{safe}
=
z_D
+
0.2g(x)\tanh(r_{context})
\]

且：

\[
0\le g(x)\le1
\]

所以只能削弱 correction，不能放大。

Stage43B 只使用 BCE。

## 9.2 结果

内部 canonical vs Current BioD2Deep：

```text
ΔBCE   -0.000635
ΔAUROC +0.000107
ΔAUPRC +0.000393
ΔF1    -0.000064
ΔMCC   +0.002502
```

但只有：

```text
2/5 seeds learned gate
3/5 fallback current BioD2Deep
```

所以结论：

\[
\boxed{
Gate\text{-}only + BCE supervision 不够
}
\]

Stage43B：

\[
\boxed{\text{PASS as ablation / NOT FINAL}}
\]

---

# 10. Stage43C — Ranking + Preserve SafeGate

脚本：

```text
scripts/43c_train_rank_preserve_safegate.py
```

核心：

\[
L
=
L_{BCE}
+
\lambda_{rank}L_{rank}
+
\lambda_{preserve}L_{preserve}
\]

## 10.1 Ranking Loss

\[
L_{rank}
=
softplus(-(z_+-z_-))
\]

目标：
显式改善正负样本排序。

## 10.2 Preserve Loss

只保护 D2Deep 原本正确且 high-margin 的样本：

\[
m_D=(2y-1)z_D
\]

当：

```text
m_D >= 0.5
```

惩罚：

\[
relu(m_D-m_{safe}-0.02)
\]

目标：
降低 TN -> FP / TP -> FN 的误伤。

## 10.3 lambda grid

内部-only：

```text
lambda_rank:
0.05
0.10
0.20

lambda_preserve:
0.02
0.05
0.10
```

每 seed 9 个组合。

external Five-Gene / DRGN 不参与：

- gradient
- lambda selection
- checkpoint selection

## 10.4 5-seed selected lambda

```text
seed42  rank=0.20  preserve=0.02
seed43  rank=0.05  preserve=0.05
seed44  rank=0.20  preserve=0.05
seed45  rank=0.05  preserve=0.05
seed46  rank=0.10  preserve=0.02
```

5/5 seeds 都真正学出了 Stage43C gate。

这一点显著优于 Stage43B 的 2/5。

## 10.5 Internal canonical 5-seed aggregate

Stage43C vs Current BioD2Deep：

```text
ΔBCE      -0.000357
ΔAUROC    +0.001839
ΔAUPRC    +0.001392
ΔF1       +0.000176
ΔMCC      +0.003228
ΔRecall   -0.001351
```

说明：

\[
\boxed{
Internal:
BCE\downarrow,
AUROC\uparrow,
AUPRC\uparrow,
F1\uparrow,
MCC\uparrow
}
\]

Stage43C 的训练机制在内部是成功的。

## 10.6 Five-Gene unseen 5-seed

Stage43C vs D2Deep：

```text
ΔBCE      -0.031093
ΔAUROC    +0.001487
ΔAUPRC    +0.000154
ΔF1       +0.014726
ΔMCC      +0.023565
ΔRecall   +0.023341
```

全面正向。

## 10.7 DRGN unseen 5-seed

Stage43C vs D2Deep：

```text
ΔBCE      +0.018355
ΔAUROC    -0.001364
ΔAUPRC    -0.001004
ΔF1       +0.017141
ΔMCC      +0.010001
ΔRecall   +0.043307
```

Stage43C vs Current BioD2Deep：

```text
ΔBCE      -0.005384
ΔAUROC    -0.000217
ΔAUPRC    -0.000106
ΔF1       -0.000329
ΔMCC      +0.000160
ΔRecall   -0.001312
```

关键结论：

> Stage43C 明显改善 internal ranking，但这种 ranking improvement 没有稳定迁移到 DRGN。

因此当前瓶颈已经从：

```text
Loss design
```

转变成：

\[
\boxed{
Seed\ stability + Cross-domain\ robustness
}
\]

## 10.8 Stage43C Gate behavior

DRGN unseen：

```text
gate_mean = 0.869314
gate_sd_across_seeds = 0.167704
frac_gate_lt_095 = 0.173406
frac_gate_lt_080 = 0.141516
```

Five-Gene unseen：

```text
gate_mean = 0.840406
gate_sd_across_seeds = 0.217862
frac_gate_lt_095 = 0.199132
frac_gate_lt_080 = 0.172234
```

Stage43C 让 Gate 更敢于削弱 context，
但跨 seed gate variance 明显增大。

Stage43C 判定：

\[
\boxed{
PASS\ as\ mechanism\ ablation
}
\]

但：

\[
\boxed{
NOT\ FINAL
}
\]

---

# 11. 当前最重要的科学判断

现阶段不能继续机械：

- 增大 lambda_rank
- 增大 preserve loss
- 加更多字段
- 加更大 MLP

因为 DRGN ranking gap 不再主要是内部目标函数问题。

当前必须区分：

## Hypothesis A
DRGN ranking gap 主要来自：

\[
\boxed{Seed\ variance}
\]

如果是，则 ensemble / consensus gate 可以解决。

## Hypothesis B
DRGN ranking gap 主要来自：

\[
\boxed{Domain\ shift}
\]

如果是，则需要：

- context dropout
- reliability regularization
- context agreement
- domain-robust gate

---

# 12. 立即下一步：Stage43D-1

## 名称

\[
\boxed{
\textbf{Stage43D-1 — 5-Seed Ensemble + Gate Stability Audit}
}
\]

### 非常重要：

\[
\boxed{\textbf{这一阶段不重新训练模型}}
\]

只读取 Stage43C 已有预测：

```text
outputs/final/stage43c_rank_preserve_safegate/
    seed42/
    seed43/
    seed44/
    seed45/
    seed46/
```

每 seed：

```text
five_gene_predictions.csv
drgn_predictions.csv
internal_validation_predictions.csv
```

和：

```text
safegate43c_g
```

---

# 13. Stage43D-1 应该做什么

## 13.1 公平 ensemble

必须比较：

```text
D2Deep ensemble
Current BioD2Deep ensemble
Stage43C ensemble
```

不能只 ensemble BioD2Deep。

推荐 ensemble 方式：

### 主分析
mean logit ensemble：

\[
\bar z
=
\frac{1}{5}\sum_s z_s
\]

然后：

\[
p=\sigma(\bar z)
\]

### sensitivity
mean probability ensemble：

\[
\bar p
=
\frac{1}{5}\sum_s p_s
\]

主论文优先 mean-logit。

---

## 13.2 Gate stability

每 mutation：

\[
\bar g
=
mean_s(g_s)
\]

\[
\sigma_g
=
std_s(g_s)
\]

分析：

- high gate disagreement 是否更容易 harmful correction
- high gate disagreement 是否更容易 ranking error
- rescued vs harmed mutation 的 gate variance
- Five-Gene vs DRGN 的 gate variance
- label0 vs label1 的 gate variance
- D2Deep confident vs uncertain 的 gate variance

---

## 13.3 Ensemble 成功判据

DRGN Mutation-Unseen 1662：

如果 ensemble 后：

```text
Stage43C ensemble vs D2Deep ensemble
```

能实现：

```text
ΔAUROC >= 0
ΔAUPRC >= 0
ΔF1 > 0
ΔMCC > 0
```

则说明：

\[
\boxed{
主要问题是 seed instability
}
\]

下一步：

\[
Consensus\ Gate
\]

如果仍然：

```text
ΔAUROC < 0
ΔAUPRC < 0
```

则说明：

\[
\boxed{
主要问题是 domain shift
}
\]

下一步：

\[
Context\ Dropout / Reliability\ Regularization
\]

---

# 14. 论文故事目前已经形成

当前论文故事可以写成：

> D2Deep provides a global mutation-induced epistatic signal. BioD2Deep complements it with explicit physicochemical, local evolutionary, structural, and regional context. Rescue/harm analysis revealed that biological context can reliably recover missed pathogenic mutations, but indiscriminate correction can also perturb otherwise correct decisions. We therefore introduced a conservative reliability-aware gate and further optimized it with ranking and preserve objectives, allowing the model to selectively retain context corrections while protecting confident baseline predictions.

最终如果 Stage43D 做出 ensemble/consensus：

> Cross-seed gate instability was then quantified and controlled to improve robustness across external mutation distributions.

---

# 15. Evaluation / benchmark 边界

现在 Five-Gene 和 DRGN 已经被多次查看并参与模型设计判断。

因此最终论文里更严谨的定位：

```text
Five-Gene / DRGN = external development / repeated external evaluation benchmarks
```

不要再写：

```text
completely untouched external test
```

最终必须新增真正 untouched：

\[
\boxed{
TP53\ DMS
}
\]

或：

```text
new temporal ClinVar split
```

作为最终独立验证。

---

# 16. 论文结果部分已完成的 3.3

之前已经生成：

```text
BioD2Deep_实验3.3_DRGN外部泛化与三训练协议验证.docx
```

3.3 主要讲 Stage42A 三协议 DRGN 结果。

如果后续 Stage43D / Final BioD2Deep 成功，
3.3 可以更新成：

```text
3.3 DRGN 外部泛化
3.3.1 Three-protocol comparison
3.3.2 Mutation-Unseen
3.3.3 Ranking/decision trade-off
3.3.4 Final selective-context model
```

---

# 17. 绘图规范

用户长期偏好：

- 顶会/顶刊科研图
- 纯白/极浅灰背景
- 二维扁平矢量
- 最多三个色彩群组
- 低饱和
- 核心创新高对比
- 信息密度高、噪音低
- 不要连接线穿文字
- 充足留白
- 英文科研图标签优先
- 结果图尽量不用大量柱状图
- 优先：
  - paired-dot
  - dumbbell
  - scatter
  - delta plot
  - heatmap
  - position landscape
- SVG 保存：
```text
pythonProject/svg/
```

---

# 18. 用户工作方式偏好

1. 所有代码文件：
   - 给完整 `.py`
   - 同时在代码/下载前给 PowerShell 运行命令

2. 分阶段推进：
   - StageXX
   - 每次明确：
     - 目的
     - 输入
     - 输出
     - PASS / NOT PASS / FREEZE
     - 下一步

3. 每次分析真实实验结果，最后必须带固定标题：

```markdown
## 结果摘要
```

内容包括：

- 当前实验/阶段
- 核心数字
- PASS / REJECT / FREEZE 决策
- immediate next step

4. 不要为了结果好而：
   - cherry-pick
   - 改 benchmark 指标
   - 用 external label 调参
   - 隐瞒负结果

5. 用户总体目标很明确：
   > “让 BioD2Deep 在多个测试的数据上体现出好的作用。”

但必须保持科学规范。

---

# 19. 新对话中请优先做的事情

第一句话应该先说明：

> 我已经接续 BioD2Deep 项目上下文。当前完成到 Stage43C，下一步是 Stage43D-1：5-seed ensemble + gate stability audit，不重新训练模型。

然后：

1. 读取/复用 Stage43C 输出路径：
```text
outputs/final/stage43c_rank_preserve_safegate/
```

2. 写：
```text
scripts/43d1_analyze_ensemble_gate_stability.py
```

3. 输入：
```text
seed42-46/five_gene_predictions.csv
seed42-46/drgn_predictions.csv
seed42-46/internal_validation_predictions.csv
```

4. 必须检查 mutation identity 对齐：
   - Five-Gene 594 每 seed 完全一致
   - DRGN 2578 每 seed 完全一致
   - primary unseen 461 / 1662

5. ensemble：
   - D2Deep
   - CurrentBioD2Deep
   - Stage43C
   - 主分析 mean-logit
   - sensitivity mean-probability

6. Gate：
   - mean_g
   - std_g
   - q25/q75/range
   - gate disagreement 与 rescue/harm、label、uncertainty 关联

7. SVG：
```text
svg/stage43d1_ensemble_metric_delta.svg
svg/stage43d1_gate_disagreement.svg
svg/stage43d1_gate_disagreement_by_transition.svg
```

8. 输出最终判断：

```text
SEED VARIANCE
or
DOMAIN SHIFT
```

9. 再决定：
   - Consensus Gate
   - or Context Dropout / Reliability Regularization

---

# 20. 下一阶段之后的总体路线

```text
Stage43A
Rescue/Harm Mechanism Analysis
        ↓
Stage43B
BCE Conservative SafeGate
        ↓
Stage43C
Ranking + Preserve SafeGate
        ↓
Stage43D-1
5-Seed Ensemble + Gate Stability Audit
        ↓
   ┌───────────────┐
   │               │
seed variance   domain shift
   │               │
   ▼               ▼
Consensus Gate  Context Dropout /
                Reliability Regularization
   │               │
   └───────┬───────┘
           ▼
Stage43E
3 Protocol × 5 Seed robustness
           ▼
Final BioD2Deep
           ▼
Stage44
Untouched TP53 DMS / temporal validation
           ▼
Ablation + Case Study + Final Paper
```

---

# 21. 当前最重要的禁止事项

新对话中不要：

1. 重新做 D2Deep MSA→ProtT5→GMM 主特征；
   official 2200D 已冻结可用。

2. 把 ProteoCast 输出称为 label；
   它们是 context features，不是标签。

3. 说 D2Deep 没有 evolution；
   D2Deep 本身已经有 MSA/evolution。

4. 用 Five-Gene / DRGN label 调 lambda 或 checkpoint；
   这两个 benchmark 已经被多次查看，更应该避免继续直接调参。

5. 根据单 seed 做最终结论。

6. 继续盲目堆字段或把所有字段大拼接。

7. 忘记 external preprocessing 必须 train-only。

---

# 22. 当前最终一句话状态

\[
\boxed{
\textbf{
BioD2Deep 已经证明 biological context 有效；
当前瓶颈不再是 feature capability，而是如何让 context correction 在不同 seed / benchmark 间稳定泛化。
}
}
\]

下一步：

\[
\boxed{
\textbf{Stage43D-1 — 5-Seed Ensemble + Gate Stability Audit}
}
\]

**不重新训练模型。**