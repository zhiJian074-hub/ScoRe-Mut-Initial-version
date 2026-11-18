# physicochemical_features.py 说明文档

## 一、这一步在整个流程中的位置

到目前为止，我们一共产出了三级脚本，层层递进：

```
Balanced_training_set.csv
        │  physicochemical.py（学习 ProSiteHunter 的理化性质查询表）
        ▼
training_physicochemical.csv          （36列，含WT/MUT/DELTA/ABS_DELTA理化性质）
        │  feature_engineering.py（学习 ProSiteHunter 的BLOSUM62替换矩阵、位置编码思路）
        ▼
training_physicochemical_v2.csv       （57列，新增替换激进程度/扰动大小/化学分组/位置/局部窗口）
        │  physicochemical_features.py（学习 ProSiteHunter 的残基级特征张量构建方式）
        ▼
physicochemical_feature_matrix.npy    （145维标准化数值特征矩阵，可直接用于模型融合）
```

本次的 `physicochemical_features.py` 是**第三级**：不再新增"物理意义"上的字段，而是把前两级已经构造好的表格字段，按照 ProSiteHunter 真正喂给神经网络之前的"特征提取（feature extraction）"方式，转换成一个**标准化、编码完毕、可直接拼接**的数值矩阵。

## 二、学习自 ProSiteHunter 的两个关键做法

我重新查看了 `predict.py` 第223~235行构造残基级特征张量 `_prop` 的代码，发现了两个此前没有完全借鉴到的细节：

### 1. BLOSUM62 不是查一个替换得分，而是取整行向量

ProSiteHunter 源码：
```python
_prop[0:24, i] = blosummap[aanamemap[aa]]
```
配合 `dataProcessingUtils_new.py` 中：
```python
blosummap = dict([(l[0], np.array([int(i) for i in l[1:]]) / 10.0) for l in blosum])
```

也就是说，ProSiteHunter 表示"这个残基是什么"时，用的不是一个标量，而是该残基在 BLOSUM62 矩阵里的**完整一行（24个数，除以10）**——这一整行本身就编码了该残基与所有其他氨基酸的替换倾向模式，是比"单一替换得分"信息量大得多的表征方式。

**在 v2 数据集里，我们对突变只算了一个 `BLOSUM62_score` 标量**（AA_orig 与 AA_targ 之间的替换得分）。这一级脚本里，我把这个思路完整搬过来：分别取出 AA_orig 和 AA_targ 各自的24维BLOSUM62行向量，再算出二者的差值向量，一共 72 维，比原来的1个标量丰富得多。

### 2. 理化性质在送入网络前会统一缩放

ProSiteHunter 源码：
```python
_prop[25:32, i] = meiler_features[aa] / 5
```

这一级脚本里，我对 v2 数据集中WT/MUT两侧各7个理化性质，同样做了"除以5"缩放，生成 `meiler_scaled` 特征（14维），确保如果您以后想让模型输入和 ProSiteHunter 原始尺度对齐，这部分特征可以直接用。

## 三、除了"借鉴"之外，还额外做的标准预处理

ProSiteHunter 直接把上述特征喂进了自己的网络，但如果您要把这些特征作为"额外分支"去和别的模型（比如序列语言模型embedding、结构特征等）做融合，通常还需要两步标准数据科学预处理，这是本脚本额外做的：

- **Z-score 标准化**：所有连续数值特征（97维：v2里的37个连续列 + 新增的72维BLOSUM62向量 + 14维meiler缩放，实际按列拼接计算）统一做均值0方差1的标准化，并把拟合好的 `StandardScaler` 保存下来——这样您以后有新的突变数据要提取同样的特征时，直接加载这个 scaler做 `transform`，不需要重新拟合，能保证训练/验证/测试数据用的是同一套标准化参数（避免数据泄漏）。
- **One-Hot 编码**：电荷/极性/体积三组分组类别字段（6列字符串）编码成数值型的 One-Hot 向量，并保存拟合好的 `OneHotEncoder`（设置了 `handle_unknown="ignore"`，即使未来数据出现训练时没见过的类别也不会报错）。

## 四、最终产出的7个文件（全部在 `physicochemical_features_output/` 目录下）

| 文件名 | 内容 | 用途 |
|---|---|---|
| `physicochemical_feature_matrix.npy` | 145维标准化数值特征矩阵 X，形状 (7510, 145) | **核心产出**，可直接 `np.load()` 读入，与其他模型的特征/embedding用 `np.concatenate` 拼接做特征融合 |
| `physicochemical_labels.npy` | 标签数组 y，形状 (7510,) | 与 X 逐行对齐的0/1标签 |
| `training_physicochemical_features.csv` | 人类可读版本，含 uniprot/position/AA_orig/AA_targ/label 等追溯列 + 全部145个数值特征列 | 方便人工查看、筛选特定特征、或用 pandas 直接分析 |
| `physicochemical_feature_names.json` | 145个特征名称列表，与 X 的列一一对应 | 方便后续按名称索引某一列，或做特征重要性分析时对照 |
| `physicochemical_scaler.pkl` | 拟合好的 `StandardScaler` 对象 | 未来新数据要复用同一套标准化参数时直接加载 |
| `physicochemical_onehot_encoder.pkl` | 拟合好的 `OneHotEncoder` 对象 | 未来新数据要复用同一套类别编码时直接加载 |
| `physicochemical_meta.json` | 记录本次特征提取用到的列名分组、缩放常数等元信息 | 方便复现或调试 |

## 五、145维特征矩阵的构成明细

| 来源 | 维度 | 说明 |
|---|---|---|
| v2原有的37个连续字段（标准化后） | 37 | WT/MUT/DELTA/ABS_DELTA理化性质(28) + BLOSUM62_score + PHYSCHEM_EUCLIDEAN_DIST + relative_position + terminal_distance + WINDOW_mean×5 |
| **新增：BLOSUM62行向量（标准化后）** | 72 | WT(24) + MUT(24) + DELTA(24)，本脚本核心复现内容 |
| **新增：meiler缩放特征（标准化后）** | 14 | WT_meiler_scaled×7 + MUT_meiler_scaled×7，与ProSiteHunter原始输入尺度对齐 |
| 化学分组One-Hot编码 | 16 | 电荷(3类×2侧=6) + 极性(2类×2侧=4) + 体积(3类×2侧=6) |
| 二值标志（原样保留） | 6 | WT/MUT_is_aromatic + 四个 `*_group_changed` |
| **合计** | **145** | |

## 六、后续如何用于模型特征融合

```python
import numpy as np
import pickle

# 加载理化性质特征分支
X_physchem = np.load("physicochemical_feature_matrix.npy")      # (7510, 145)
y = np.load("physicochemical_labels.npy")                        # (7510,)

# 假设您已有其他模型的特征/embedding，例如某个序列语言模型输出
# X_other_model = ...  # (7510, d)

# 直接按列拼接，形成融合后的特征矩阵
# X_fused = np.concatenate([X_physchem, X_other_model], axis=1)

# 若未来有新的突变数据需要提取同一套理化性质特征：
with open("physicochemical_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("physicochemical_onehot_encoder.pkl", "rb") as f:
    onehot_encoder = pickle.load(f)
# 对新数据的连续特征调用 scaler.transform(...)
# 对新数据的类别特征调用 onehot_encoder.transform(...)
# 再按本脚本相同的顺序拼接，即可得到与训练时一致的特征表示
```

## 七、用法

```bash
python physicochemical_features.py \
    --input training_physicochemical_v2.csv \
    --outdir ./physicochemical_features_output
```
