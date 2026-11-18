# 3.2 五基因临床相关突变下游验证：BioD2Deep在高基线下实现稳定的概率与决策边界优化

为进一步评估 BioD2Deep 在具体疾病相关蛋白上的下游表现，我们在由 **AR、BRAF、CHEK2、PTEN 和 TP53** 构成的五基因 ClinVar 突变集合上进行了冻结模型评估。该集合共包含 **594 个 missense variants**，其中 AR、BRAF、CHEK2、PTEN 和 TP53 分别包含 111、77、9、164 和 233 个样本。为避免单一随机初始化造成偶然性，我们采用与主实验一致的 mutation-grouped 设置（split seed = 42），并在 model seeds 42–46 上进行五次匹配评估。所有 D2Deep 与 BioD2Deep 结果均采用相同 seed 的冻结模型进行配对比较，推理过程中不进行额外训练、阈值调整或校准。需要说明的是，该五基因集合在早期 PhysChem 开发阶段曾用于结果观察，因此本文将其定位为 **development downstream benchmark**，而非完全未触碰的独立外部测试集。

## 3.2.1 Overall downstream performance

在全部 594 个突变上，D2Deep 已经取得较高的基础性能（AUROC = **0.9506 ± 0.0167**，AUPRC = **0.9870 ± 0.0040**），因此进一步提升排序指标本身具有明显的高基线和天花板效应。在此基础上，BioD2Deep 仍将 AUROC 提升至 **0.9553 ± 0.0136**（Δ = **+0.0047**），AUPRC 提升至 **0.9881 ± 0.0034**（Δ = **+0.0010**）。相比排序指标，更明显的收益出现在固定阈值下的分类质量：F1 从 **0.8901 ± 0.0305** 提升至 **0.9056 ± 0.0230**（Δ = **+0.0155**），MCC 从 **0.6435 ± 0.0607** 提升至 **0.6714 ± 0.0501**（Δ = **+0.0279**），Recall 从 **0.8138 ± 0.0523** 提升至 **0.8407 ± 0.0412**（Δ = **+0.0268**），Accuracy 同时提高 **+0.0202**。此外，BCE loss 从 **0.3674 ± 0.0528** 降低至 **0.3417 ± 0.0422**（Δ = **−0.0257**），说明显式生物上下文不仅改变少量阈值决策，也改善了整体概率层面的拟合质量。

更重要的是，上述改善并非由个别随机种子驱动。在五个 matched seeds 中，BioD2Deep 在 **BCE loss、AUROC、AUPRC、F1、MCC 和 Recall 上均实现 5/5 一致改善**。Precision 仅轻微下降 **0.0014**，Specificity 平均下降 **0.0068**，说明最终模型的主要变化是将操作点适度推向更高的有害突变敏感度，而不是以明显牺牲精确率为代价换取召回率。结合 BioD2Deep 的 bounded residual 设计，这些结果更支持“在保留 D2Deep 全局上位效应表示的基础上进行局部、上下文依赖的概率修正”，而不是对原始预测排序进行大规模重构。

### Table 3.2A. Overall five-gene downstream performance

| Metric | D2Deep | BioD2Deep | Δ (BioD2Deep − D2Deep) | Seed direction |
|---|---:|---:|---:|---:|
| BCE loss | 0.3674 ± 0.0528 | **0.3417 ± 0.0422** | **−0.0257** | **5/5 better** |
| AUROC | 0.9506 ± 0.0167 | **0.9553 ± 0.0136** | **+0.0047** | **5/5 better** |
| AUPRC | 0.9870 ± 0.0040 | **0.9881 ± 0.0034** | **+0.0010** | **5/5 better** |
| F1 | 0.8901 ± 0.0305 | **0.9056 ± 0.0230** | **+0.0155** | **5/5 better** |
| MCC | 0.6435 ± 0.0607 | **0.6714 ± 0.0501** | **+0.0279** | **5/5 better** |
| Accuracy | 0.8397 ± 0.0405 | **0.8599 ± 0.0313** | **+0.0202** | — |
| Precision | **0.9839 ± 0.0040** | 0.9824 ± 0.0030 | −0.0014 | — |
| Recall | 0.8138 ± 0.0523 | **0.8407 ± 0.0412** | **+0.0268** | **5/5 better** |
| Specificity | **0.9453 ± 0.0155** | 0.9385 ± 0.0127 | −0.0068 | — |

## 3.2.2 Seen-mutation 与 unseen-mutation 分层分析

五基因集合中的 594 个突变均来自训练阶段已经出现过的蛋白，但具体替换是否在训练池中出现存在明显差异。其中 **133 个突变属于 seen protein + seen mutation**，另有 **461 个突变属于 seen protein + unseen mutation**。由于两组标签分布存在显著差异（seen subset：93 negative / 40 positive；unseen subset：24 negative / 437 positive），因此两组绝对指标不能被简单地横向比较；本实验更关注各组内部 BioD2Deep 相对 D2Deep 的配对变化。

在 133 个 seen mutations 上，BioD2Deep 的排序改善较为明显：AUROC 平均提高 **+0.0146**，AUPRC 提高 **+0.0079**；同时 F1、MCC 和 Recall 分别提高 **+0.0252、+0.0311 和 +0.0450**。其中 BCE loss、AUROC 和 AUPRC 在五个 seeds 上均实现 **5/5 改善**，F1、MCC 和 Recall 则为 **4/5 改善**。这表明即使具体突变已经在训练池中出现，多尺度 biological context 仍可以在已有 D2Deep 表示之上提供额外的概率和决策修正。

在 461 个 unseen mutations 上，BioD2Deep 的收益呈现出不同模式。AUROC 和 AUPRC 的平均变化仅为 **+0.0002** 和 **+0.0001**，而 F1、MCC、Accuracy 和 Recall 分别提高 **+0.0146、+0.0166、+0.0226 和 +0.0252**，BCE loss 则进一步降低 **−0.0295**。尤其值得注意的是，F1、Recall 和 BCE loss 在 **5/5 seeds** 上均得到改善。由于该子集包含 437 个 positive variants 和仅 24 个 negative variants，AUPRC 基线已经达到约 **0.996**，存在明显的 ceiling effect。因此，unseen-mutation 结果不应被解释为“BioD2Deep 显著重新排序了未见突变”，更准确的结论是：**对于已知蛋白上的未见具体替换，显式 biological context 主要改善概率层面的拟合和固定阈值下的有害突变识别，而非大幅改变全局排序。**

这一结果与模型设计本身具有一致性。BioD2Deep 并不试图取代 D2Deep 的全局 epistatic representation，而是通过 physicochemical perturbation、local evolutionary constraint、reliability-aware structural context 和 regional semantics 对原始 logit 施加受限残差修正。因此，当 D2Deep 已经能够提供较强排序能力时，BioD2Deep 的主要增益更可能表现为靠近决策边界的 mutation 被向正确方向重新校正。

### Table 3.2B. Generalization subgroup paired improvements

| Subset | n | Δ AUROC | Δ AUPRC | Δ F1 | Δ MCC | Δ Recall | Δ BCE loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seen protein + seen mutation | 133 | **+0.0146** | **+0.0079** | **+0.0252** | **+0.0311** | **+0.0450** | **−0.0125** |
| Seen protein + unseen mutation | 461 | +0.0002 | +0.0001 | **+0.0146** | **+0.0166** | **+0.0252** | **−0.0295** |

## 3.2.3 Gene-specific effects reveal context-dependent heterogeneity

进一步的 gene-specific 分析显示，BioD2Deep 的收益并非在所有蛋白上均匀出现，而是呈现明显的蛋白依赖性，这与“mutation effects are context-dependent across biological scales”的建模假设一致。

在 **TP53（n = 233；83 negative / 150 positive）** 上，BioD2Deep 展现出最有说服力的固定阈值决策改善：F1 平均提高 **+0.0267**，MCC 提高 **+0.0375**，Accuracy 提高 **+0.0266**，Recall 提高 **+0.0467**，且 F1、MCC 和 Recall 均在 **5/5 seeds** 上提升。由于 TP53 的标签分布相比其他基因更为均衡，该结果比极端不平衡的小样本基因更具有解释价值，提示 BioD2Deep 能够稳定地恢复一部分被 D2Deep 漏判的 deleterious mutations。

在 **AR（n = 111）** 上，BioD2Deep 表现为较为保守但稳定的 refinement：F1、MCC 和 Recall 分别提高 **+0.0074、+0.0193 和 +0.0126**，同时 Specificity 基本保持不变。**BRAF（n = 77）** 的变化较小，更多表现为 probability-level refinement 而非大量阈值决策变化。**PTEN（n = 164）** 的 AUROC 平均提高 **+0.0209**，并在 5/5 seeds 上改善，但该基因子集仅包含 1 个 negative variant，因此该 AUROC 增益只能作为描述性结果，不宜作为强泛化证据。类似地，**CHEK2 仅有 9 个样本**，尽管个别阈值指标变化较大，但统计不稳定，因此仅保留用于完整性展示，不作主要结论。

### Table 3.2C. Gene-specific paired improvements

| Gene | n | label0 / label1 | Δ AUROC | Δ F1 | Δ MCC | Δ Recall | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| AR | 111 | 16 / 95 | +0.0018 | +0.0074 | +0.0193 | +0.0126 | Conservative, stable refinement |
| BRAF | 77 | 10 / 67 | +0.0033 | +0.0015 | +0.0087 | +0.0030 | Mainly probability-level refinement |
| CHEK2 | 9 | 7 / 2 | 0.0000 | +0.1333 | +0.1323 | +0.1000 | Too small for strong inference |
| PTEN | 164 | 1 / 163 | +0.0209 | +0.0168 | +0.0095 | +0.0258 | Descriptive only due extreme imbalance |
| TP53 | 233 | 83 / 150 | +0.0018 | **+0.0267** | **+0.0375** | **+0.0467** | Strongest decision-level evidence |

## 3.2.4 Result interpretation

总体而言，五基因实验并不支持将 BioD2Deep 描述为一个“显著重新排序所有 mutation 的模型”。相反，结果更清楚地揭示了其实际作用方式：在 D2Deep 已具有较高排序能力的前提下，BioD2Deep 通过显式 physicochemical、evolutionary、structural 和 regional context 对原始 epistatic score 进行 bounded、context-dependent refinement，使部分接近错误决策边界的 mutation 被推向正确方向。因此，本实验中最稳定且最有解释力的增益体现在 **BCE loss、F1、MCC 和 Recall**，而 AUROC/AUPRC 的平均增幅相对较小。

这一观察进一步支持 BioD2Deep 的核心设计思想：**显式 biological context 的价值并不必然体现为大幅改变全局 ranking，而可以体现为在高基线模型之上对困难 mutation 进行稳定、可解释的局部修正。** 因此，下一步分析将从总体性能转向 mutation-level rescue mechanism，重点研究 D2Deep 错误而被 BioD2Deep 纠正的突变，并结合 physicochemical residual、local evolution、structure core、regional expert 和 adaptive gate 分析这些修正发生的具体生物学上下文。
