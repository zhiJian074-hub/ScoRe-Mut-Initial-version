# BioD2Deep：显式理化扰动与局部进化上下文增强

> **论文阶段性方法稿（PhysChem + Local Evolution）**  
> 当前结果基于开发配置：`split_seed=42`、`model_seed=45`、`mutation_grouped`、`strength=0.2`。  
> 最终论文主结果应在模型结构和超参数冻结后，以多随机种子均值 ± 标准差及置信区间替换单 seed 数值。

---

## 1. Method Overview

D2Deep 通过其原始进化建模流程学习突变引起的全局上位效应（global epistatic effect）。在此基础上，我们进一步引入两类互补的显式生物信息：

1. **Physicochemical perturbation**：描述野生型残基到突变残基发生的基础理化改变；
2. **Local evolutionary context**：描述具体突变及其所在残基位置受到的局部进化约束。

我们的目标并不是使用低维人工特征替代 D2Deep，而是将这些具有明确生物意义的上下文作为一个**受限的残差修正信号（bounded residual correction）**，对 D2Deep 的预测进行保守增强。

整体形式为：

\[
z_{\mathrm{BioD2Deep}}
=
z_{\mathrm{D2Deep}}
+\lambda\tanh(r_{\mathrm{bio}})
\]

当前开发阶段固定：

\[
\lambda=0.2
\]

因此：

\[
|\Delta z|\le 0.2
\]

该设计确保辅助生物信息不会覆盖 D2Deep 已学习到的全局表示，而主要作用于预测边界附近的样本。

---

# 2. Explicit Physicochemical Perturbation

## 2.1 Physicochemical Feature Construction

虽然 D2Deep 已编码序列及进化相关信息，但其高维表示并未显式描述一次氨基酸替换所造成的基础化学变化。为此，我们引入五类可解释的氨基酸理化性质：

- steric parameter；
- polarizability；
- side-chain volume；
- hydrophobicity；
- isoelectric point。

对于每一种性质分别记录：

\[
x_i^{WT},\quad x_i^{MUT},\quad \Delta x_i
\]

其中：

\[
\Delta x_i=x_i^{MUT}-x_i^{WT}
\]

因此，每个 missense mutation 得到一个 15 维理化特征向量：

\[
x_{\mathrm{phys}}
=
[x_1^{WT},x_1^{MUT},\Delta x_1,\ldots,x_5^{WT},x_5^{MUT},\Delta x_5]
\]

所有连续特征仅使用 training split 拟合标准化参数：

\[
\widetilde{x}=\frac{x-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}
\]

以避免 validation information leakage。

## 2.2 Stable Physicochemical Residual

使用轻量线性模型将 15 维理化信息压缩为 mutation-specific correction score：

\[
r_{\mathrm{phys}}
=
w_{\mathrm{phys}}^T\widetilde{x}_{\mathrm{phys}}+b_{\mathrm{phys}}
\]

随后在 D2Deep logit 上施加有界残差：

\[
\boxed{
z_{\mathrm{BioPhys}}
=
z_{\mathrm{D2Deep}}
+0.2\tanh(r_{\mathrm{phys}})
}
\]

该设计保留 D2Deep 作为主要预测骨干，并限制人工理化特征对原始预测的最大干预，使其承担可解释的 **conservative mutation-specific correction**。

---

# 3. Local Evolutionary Context

## 3.1 Motivation

D2Deep 本身已经利用进化信息，因此本研究并不将 ProteoCast 的 MSA 作为新的独立输入，也不声称 D2Deep 缺乏 evolutionary information。我们的目标是利用 ProteoCast 生成的**显式局部进化上下文**，补充 D2Deep 的全局上位效应表示。

第一阶段使用三个字段：

\[
x_{\mathrm{evo}}
=
[
GEMME_{\mathrm{variant}},
GEMME_{\mathrm{mean}},
Confidence
]
\]

### GEMME variant score

描述一个具体氨基酸替换在当前蛋白进化背景下受到的约束，即 **mutation-level evolutionary effect**。

### GEMME mean

描述该 residue 对不同可能替换的整体敏感程度，即 **residue-level evolutionary sensitivity**。

### LocalConfidence

描述局部 evolutionary signal 的可靠性。LocalConfidence 不是 pathogenicity score，而是 reliability signal。

## 3.2 Coverage and Missing-value Handling

在 6608 条 D2Deep 训练样本中：

\[
6547/6608=99.08\%
\]

具有完整 Local Evolution 信息。

在 mutation-grouped protocol 下：

- training：\(5892/5946\)；
- validation：\(655/662\)。

对于缺失 ProteoCast 信息的样本，我们不删除数据，而定义 availability mask：

\[
m_{\mathrm{evo}}\in\{0,1\}
\]

当局部进化信息不可用时：

\[
m_{\mathrm{evo}}=0
\]

从而令：

\[
r_{\mathrm{evo}}=0
\]

使模型自然退化为 BioPhys-D2Deep。

---

# 4. Evolution-conditioned Biological Residual

两个连续进化变量仅使用 training split 的统计量进行标准化。随后学习：

\[
r_{\mathrm{evo}}
=
m_{\mathrm{evo}}
\left(
w_{\mathrm{evo}}^Tx_{\mathrm{evo}}+b_{\mathrm{evo}}
\right)
\]

当前 Evolution conditioner 仅包含 3 个 feature weights 和 1 个 bias，因此只新增：

\[
\boxed{4\ \text{trainable parameters}}
\]

参数全部由零初始化：

\[
w_{\mathrm{evo}}=0,\qquad b_{\mathrm{evo}}=0
\]

因此训练开始时严格满足：

\[
z_{\mathrm{new}}=z_{\mathrm{BioPhys}}
\]

当前开发阶段，PhysChem 与 Evolution 在统一 biological residual space 中融合：

\[
r_{\mathrm{bio}}
=
r_{\mathrm{phys}}+r_{\mathrm{evo}}
\]

最终：

\[
\boxed{
z_{\mathrm{BioPhysEvo}}
=
z_{\mathrm{D2Deep}}
+0.2\tanh(r_{\mathrm{phys}}+r_{\mathrm{evo}})
}
\]

这一结构可解释为：

- PhysChem 描述“发生了什么化学变化”；
- Local Evolution 描述“该变化发生在怎样的进化约束环境中”；
- D2Deep 提供全局上位效应背景。

---

# 5. Development Results

## 5.1 Physicochemical Enhancement

在固定 bounded residual fusion 后，BioPhys-D2Deep 在三种泛化协议中的 AUROC 均较 D2Deep 提升：

| Protocol | D2Deep AUROC | BioPhys AUROC | Δ |
|---|---:|---:|---:|
| Row-stratified | 0.7580 | 0.7668 | +0.0088 |
| Mutation-grouped | 0.7468 | 0.7570 | +0.0102 |
| Canonical-grouped | 0.7265 | 0.7316 | +0.0051 |

AUPRC 在三个协议中也均获得提升。尤其是在 canonical-grouped 场景下，AUROC、AUPRC、F1 和 MCC 四项指标均获得改善，说明显式理化扰动对于 unseen-protein generalization 仍具有互补价值。

阶段性结论：

> **Explicit physicochemical perturbations provide complementary information to the global epistatic representation learned by D2Deep, yielding consistent improvements in mutation ranking across increasingly stringent generalization settings.**

## 5.2 Additional Gain from Local Evolution

在 mutation-grouped 开发设置下，进一步加入 ProteoCast Local Evolution 后得到：

| Metric | D2Deep | BioPhys-D2Deep | + Local Evolution | Δ vs BioPhys |
|---|---:|---:|---:|---:|
| AUROC | 0.746783 | 0.757029 | **0.759438** | **+0.002409** |
| AUPRC | 0.745914 | 0.750295 | **0.751576** | **+0.001281** |
| F1 | 0.610101 | 0.610778 | **0.613546** | **+0.002767** |
| MCC | 0.410955 | 0.403059 | **0.406148** | **+0.003089** |
| Precision | 0.758794 | 0.746341 | **0.747573** | +0.001231 |
| Recall | 0.510135 | 0.516892 | **0.520270** | +0.003378 |
| Specificity | 0.868852 | 0.857923 | **0.857923** | 0 |

Local Evolution 在不进一步降低 specificity 的情况下，同时提高 AUROC、AUPRC、F1 和 MCC。

---

# 6. Current Interpretation

当前模型可以从三个层次理解：

\[
\boxed{
\text{Global Epistatic Effect}
\rightarrow
\text{Explicit Biochemical Perturbation}
\rightarrow
\text{Local Evolutionary Constraint}
}
\]

- **D2Deep**：一个 mutation 在整体序列与进化背景下产生怎样的全局上位效应？
- **PhysChem**：WT→MUT 产生了怎样的基础物理化学改变？
- **Local Evolution**：这种改变发生在一个 evolutionary tolerant 还是 constrained 的局部位置？

因此，核心思想并不是简单堆叠人工特征，而是逐层增加不同生物语义尺度的 context，并限制其只能对 D2Deep 进行受控修正。

---

# 7. Current Additive Fusion vs. Final BioD2Deep Fusion

目前：

\[
r_{\mathrm{bio}}=r_{\mathrm{phys}}+r_{\mathrm{evo}}
\]

属于**模块探索阶段的低容量 additive residual formulation**。其目的不是追求最终网络复杂度，而是：

1. 单独验证每类生物信息是否具有独立增益；
2. 保证每一步都能与上一阶段进行严格消融；
3. 避免高容量融合造成不稳定或掩盖真实特征贡献。

因此，当前 additive residual **不必作为最终 BioD2Deep 的唯一融合形式**。

在 PhysChem、Evolution、Structure 与 Region 的独立贡献全部验证后，可以进一步构建轻量的 **hierarchical context-aware fusion module**。

例如分别构建：

\[
h_p=f_p(x_{\mathrm{phys}}),\quad
h_e=f_e(x_{\mathrm{evo}}),\quad
h_s=f_s(x_{\mathrm{struct}}),\quad
h_r=f_r(x_{\mathrm{region}})
\]

再显式学习跨层交互：

\[
h_{pe}=h_p\odot h_e
\]

\[
h_{ps}=h_p\odot h_s
\]

\[
h_{es}=h_e\odot h_s
\]

形成上下文表示：

\[
h_{ctx}=
[ h_p;h_e;h_s;h_r;h_{pe};h_{ps};h_{es} ]
\]

并学习 adaptive gate：

\[
g_{ctx}=\sigma(W_g h_{ctx}+b_g)
\]

以及最终 context residual：

\[
r_{ctx}=w_o^T\tanh(W_c h_{ctx}+b_c)
\]

最终仍然保留 D2Deep 主干及 bounded correction：

\[
\boxed{
z_{final}
=
z_{\mathrm{D2Deep}}
+\lambda\tanh(g_{ctx}\cdot r_{ctx})
}
\]

这样最终模型不仅学习“每个特征权重多大”，还能够学习：

- PhysChem × Evolution；
- PhysChem × Structure；
- Evolution × Structure；
- Region 对局部效应的调节；
- 不同 mutation 对各类 context 的动态依赖程度。

因此最终创新重点可以落在：

\[
\boxed{
\text{hierarchical biological context modeling}
+
\text{adaptive interaction}
+
\text{bounded residual refinement}
}
\]

而不是简单依赖模型参数数量。

---

# 8. Next Stage: Structural Context

下一阶段加入 ProteoCast structural context：

\[
x_{\mathrm{struct}}=[burial\_weight,pLDDT]
\]

其中：

- `burial_weight` 描述 mutation residue 的埋藏程度；
- `pLDDT` 描述对应局部结构预测的可靠程度。

在模块探索阶段，Structure 仍采用最小增量方式：

\[
r_{\mathrm{struct}}
=
m_{\mathrm{struct}}
(w_{\mathrm{struct}}^Tx_{\mathrm{struct}}+b_{\mathrm{struct}})
\]

并加入统一 biological residual：

\[
z
=
z_{\mathrm{D2Deep}}
+0.2\tanh(r_{\mathrm{phys}}+r_{\mathrm{evo}}+r_{\mathrm{struct}})
\]

该实验只回答一个问题：

> **Structural context 是否能在 PhysChem + Local Evolution 的基础上继续提供独立预测增益？**

若 Structure 与后续 Region 均通过独立验证，再进入最终 hierarchical adaptive fusion 的统一设计与调参阶段。

---

## Stage Summary

当前模型演化链：

\[
\boxed{
\mathrm{D2Deep}
\rightarrow
\mathrm{BioPhys\mbox{-}D2Deep}
\rightarrow
\mathrm{BioPhysEvo\mbox{-}D2Deep}
}
\]

下一阶段：

\[
\boxed{+\mathrm{Structure}}
\]

随后：

\[
\boxed{+\mathrm{Region}}
\]

最终在所有生物上下文模块完成独立验证后，统一构建并冻结完整 **BioD2Deep**。
