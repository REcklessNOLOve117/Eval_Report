# Update


## 1. 概览
- **姿态矢量图**：传入数据集中的骨架位置描述文件，生成用于文章插入的矢量图。
- **单模态评估**：
  - **Music（UCI 验证集，N=80）**：Accuracy=**0.775**，Macro‑F1=**0.762**，Kappa=**0.695**，ROC‑AUC(macro)=**0.939**，PR‑AUC(macro)=**0.828**，NLL=**0.634**，ECE=**0.127**。
  - **Face（FER‑7→4 类映射）**：Accuracy=**0.694**，Macro‑F1=**0.655**，Kappa=**0.557**，ROC‑AUC(macro)=**0.882**，PR‑AUC(macro)=**0.716**，ECE=**0.0127**。
- **现状限制**：缺少**跨模态对齐的 GT**，暂无法对融合效果做监督指标评估。已提出 3 条可行路径（见 §6）。

---

## 2. 温度缩放（TS）落地方案
1. 在带标签的验证集上运行（`--with_labels`），收集一批 `logits_val, y_val`；
2. 执行 `fit_temperature(logits_val, y_val)` 学到 **T**（标量），保存到 `ts.json`（只保存该数字）；
3. 任何推理阶段：使用 **`logits / T` → softmax**，再进行融合/落盘。

> **融合建议**：对 *face* / *music*（未来含 *dance*）分别校准得到 `T_face, T_music, (T_dance)`，将**校准后概率**用于等权或加权融合。

---

## 3. 单模态详细指标

### 3.1 Music（4 类：angry / happy / sad / neutral）
- **样本数**：80  
- **整体**：
  - Accuracy = **0.775**
  - Macro‑F1 = **0.762**
  - Cohen’s Kappa = **0.695**
  - ROC‑AUC (macro) = **0.939**
  - PR‑AUC (macro) = **0.828**
  - NLL = **0.634**
  - ECE = **0.127**
- **类别召回（粗略）**：angry ≈ 18/21=0.857；happy ≈ 20/24=0.833；sad ≈ 16/24=0.667；neutral ≈ 8/11=0.727。
- **Per‑class F1**：angry **0.837** / happy **0.800** / sad **0.744** / neutral **0.667**

**混淆矩阵（真实为行，预测为列）**：  
|      | angry | happy | sad | neutral |
|:----:|:-----:|:-----:|:---:|:------:|
| angry   | 18 | 3 | 0 | 0 |
| happy   | 3  | 20| 1 | 0 |
| sad     | 1  | 2 | 16| 5 |
| neutral | 0  | 1 | 2 | 8 |

> **诊断**：整体可分性强（ROC‑AUC 高），但 ECE=0.127 显示**置信度偏差**，建议启用 TS；`sad` 与 `neutral` 存在边界压力。

---

### 3.2 Face（4 类：angry / happy / sad / neutral；由 FER‑7 合并映射）
- **整体**：
  - Accuracy = **0.694**
  - Cohen’s κ = **0.557**
  - Macro‑F1 = **0.655**
  - ROC‑AUC (macro) = **0.882**
  - PR‑AUC (macro) = **0.716**
  - ECE = **0.0127**
- **Per‑class F1**：angry **0.595** / happy **0.829** / sad **0.463** / neutral **0.735**

> **诊断**：`happy / neutral` 稳定；`sad` 为短板（F1=0.463、PR‑AUC=0.506）。CANON 的 *fear/surprise → neutral* 合并导致 neutral 样本量增大，也增加了与 `sad` 的混淆压力。建议：类平衡/困难样本挖掘/阈值优化 + TS。

- **模型/性能（AlexNet, 224×224）**：Params ≈ **57.0M**；FLOPs ≈ **1.42 GFLOPs**；
  平均 **0.0549 s/batch**（bs=128）→ 约 **0.43 ms/样本**（仅算 GPU 前向；端到端会更长）。

---

## 4. 推理与复现实验命令

### Face 推理（推理时做标签对齐）
```bash
python -m tools.infer   --img_list_csv data/archive/val_img.csv   --ckpt checkpoints_fer2013/alexnet_fer7_best.pth   --out_json outputs/face_probs.json
```

### Music 推理（带标签评估）
```bash
python -m music_emotion.inferv2   --val_csv music/uci_val.csv   --ckpt checkpoints_music/music_crnn_uci_best.pth   --out_json outputs/music_probs.json   --with_labels
```

> **TS 使用方式建议**：在上述推理脚本中加入
> `--ts_fit --ts_out outputs/ts_face.json`（学习并保存 T）或
> `--ts_in outputs/ts_face.json`（加载并应用 T）。

---

## 5. 融合评估现状
- 目前**缺少跨模态对齐的 GT**，无法计算融合后的 Accuracy / F1 / AUC 等**监督指标**。

### 替代/推进方案（Demo 已准备）
1. **无监督 Proxy 指标**：entropy、gini impurity、sharpness 等，作为校准/融合的相对比较依据；  
2. **少量人工标注**：抽样对齐一小批多模态样本，作为“迷你验证集”推进融合策略选择；  
3. **规则生成伪标签**：采用等权策略生成临时标签（或以置信度阈值筛选高置信样本）形成弱 GT，进入融合验证。

> **建议路线**：先做 **TS→Proxy 指标对比**，并并行推进 **小样本人工标注**。

---

## 6. 附录

### 6.1 Music 混淆矩阵（真实=行，预测=列）
|        | angry | happy | sad | neutral |
|:------:|:-----:|:-----:|:---:|:------:|
| angry  | 18    | 3     | 0   | 0      |
| happy  | 3     | 20    | 1   | 0      |
| sad    | 1     | 2     | 16  | 5      |
| neutral| 0     | 1     | 2   | 8      |

### 6.2 Face 混淆矩阵（真实=行，预测=列）
|        | angry | happy | sad | neutral |
|:------:|:-----:|:-----:|:---:|:------:|
| angry  | 648   | 41    | 94  | 286    |
| happy  | 49    | 1432  | 56  | 237    |
| sad    | 166   | 75    | 520 | 486    |
| neutral| 247   | 131   | 331 | 2379   |
