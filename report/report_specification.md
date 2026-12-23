# 鲁棒 HCSRSNet 报告生成规格

> **本文档是后续写报告的内容规格，不是报告正文。** 正文应依据本文件所列证据，写入独立的 LaTeX 章节文件；不要把整篇报告正文写在 `main.tex`。

## 1. 报告定位

- **建议题目：**面向局部历史输入损坏的鲁棒选择性表示时间序列预测
- **报告类型：**算法改进与实验分析
- **目标长度：**正文与参考文献总计不超过 10 页。
- **核心论点：**在受控的局部历史缺失/异常评测中，鲁棒 HCSRSNet 在 ETTh1、ETTh2 的四个预测长度等权平均误差低于 SRSNet；但效果随 horizon 变化，并带来显著训练和推理开销。
- **结论边界：**当前鲁棒实验只有一个随机种子、两个 ETT 数据集和一种合成 mixed corruption；不能声称在所有数据集、干净输入或真实故障下都更优。

## 2. 章节结构与写作要求

### 摘要

用一段说明：预测问题、历史局部损坏风险、鲁棒 HCSRSNet 的两个机制、ETTh1/ETTh2 的主要等权平均结果，以及单 seed/合成扰动的边界。避免“全面超过 SRSNet”等绝对措辞。

### 第 1 部分：研究背景与问题定义

需要回答：

1. 长时序预测和 patch-based 表示解决什么问题？
2. 原始 SRS 的 Selective Patching、Dynamic Reassembly 和 Adaptive Fusion 是什么？
3. 局部缺失或异常为什么可能让候选 patch 评分器选中不可靠信息？
4. 本报告研究的问题是什么，研究结论适用到哪里？

统一定义符号：
\[
\mathbf X\in\mathbb R^{B\times T\times C},\quad
\mathbf Y\in\mathbb R^{B\times L\times C},\quad
\widehat{\mathbf Y}=f_\theta(\mathbf X).
\]
说明 ETTh1/ETTh2 是小时级、多变量变压器温度/负荷序列；当前配置 `target_channel=null`，所有通道均作为预测目标。

### 第 2 部分：改进方法与实验设计

#### 2.1 原始 SRS 及 HCS 扩展

定义 patch 数和候选数：
\[
n=\left\lceil\frac{T-p}{s}\right\rceil+1,\qquad K=(n-1)s+1.
\]
原 SRS 对候选 patch 评分、硬选择并重排。说明 HCS 的核心变化：未来长度被分成 \(G=3\) 个固定连续区间；区间 embedding 与当前窗口上下文生成查询，每个区间独立评分和选择历史候选 patch。区间边界是预设的，不是模型学习出来的；patch 可以跨区间重复选择。

候选编码、窗口上下文、区间查询和评分公式必须给出：
\[
\mathbf h_{b,c,k}=\operatorname{ReLU}(W_p\mathbf P_{b,c,k}+\mathbf b_p),
\qquad
\mathbf c_{b,c}=\frac1K\sum_k\mathbf h_{b,c,k},
\]
\[
\mathbf q_{b,c,g}
=\tanh\!\left(W_q[\mathbf c_{b,c};\mathbf e_g]+\mathbf b_q\right),
\]
\[
s_{b,c,k,g,j}
=\left[W_o\tanh(W_h\mathbf h_{b,c,k}+W_q'\mathbf q_{b,c,g})+\mathbf b_o\right]_j,
\qquad
i_{b,c,g,j}=\arg\max_k s_{b,c,k,g,j}.
\]
再说明区间表示如何经过重排、融合和区间预测头生成分段预测，并拼接为完整 horizon。

#### 2.2 鲁棒训练设计

说明训练扰动只作用在历史输入，不改未来标签：

- 每隔 2 个训练 batch 执行一次额外鲁棒分支。
- 每个样本-变量以概率 0.5 抽取一个连续 24 步片段。
- 训练扰动随机选均值填充（模拟缺失）或加高斯噪声（标准差为该窗口标准差的 4 倍）。
- 为每个候选 patch 建立是否覆盖受损位置的掩码。

准确给出训练损失：
\[
\mathcal L
=\mathcal L_{\rm clean}
+0.5\mathcal L_{\rm corrupt}
+0.05\mathcal L_{\rm cons}
+0.05\mathcal L_{\rm mass}.
\]
\(\mathcal L_{\rm cons}\) 是未受损候选上的 clean/corrupt 选择分布 KL；\(\mathcal L_{\rm mass}\) 惩罚 corrupt 视图把概率分配给覆盖受损位置的候选 patch。未来目标只用于预测损失，不用于前向 patch 评分。

#### 2.3 实验协议

- 数据集：ETTh1、ETTh2；频率 1 小时；数据集描述采用原论文信息。
- 预测长度：96、192、336、720；输入长度：512；patch 长度/步长：24/24。
- 划分：rolling config 的 `tv_ratio=0.8`、ETTh1/ETTh2 `train_ratio_in_tv=0.75`，约为 60/20/20 的时间划分。
- 公共配置：seed 2026、batch 32、\(d_{\rm model}=256\)、dropout 0.1、\(G=3\)。
- 对照：SRSNet（训练不加鲁棒扰动）与鲁棒训练 HCSRSNet；验证和测试应使用同一 mixed corruption。
- 测试扰动：历史窗口最近 24 步；偶数编号变量均值填充，奇数编号变量施加约 \(4\sigma\) 的固定异常偏移；未来目标干净。
- 指标：归一化 MSE、MAE、RMSE；另报训练/推理耗时和保存预测值所得的分段误差。
- 报告结果时注明所有鲁棒主实验目前为 seed 2026；不得据此宣称统计显著。

### 第 3 部分：实验结果与分析

依次写：

1. **原论文复现：**原论文 ETTh1、horizon=96 的 SRSNet 结果约为 MSE 0.366、MAE 0.394；本地干净输入复现（seed 2021）为归一化 MSE 0.3655、MAE 0.3941。明确本地干净复现目前仅核验该一个设置，不称为完整多数据集复现。
2. **鲁棒主结果：**用下表的完整数据比较每个数据集、每个预测长度的 SRSNet 与鲁棒 HCSRSNet。
3. **平均方法：**对四个 horizon 做简单等权算术平均；标注非按测试样本量加权。
4. **分段误差：**补充 horizon=192 的三个 64 步预测区间误差，指标注明为保存预测数组尺度。
5. **效率：**报告四个 horizon 的平均训练/推理耗时；强调机器依赖性。
6. **失败模式：**说明 HCS 在某些 horizon 退化，不能只突出宏平均。

#### ETTh1 鲁棒结果（MSE_norm / MAE_norm）

| Horizon | SRSNet | 鲁棒 HCSRSNet | HCS 对 SRS 的 MSE 变化 |
|---:|---:|---:|---:|
| 96  | 0.7655 / 0.6579 | 0.7569 / 0.6526 | -1.12% |
| 192 | 0.7141 / 0.6310 | 0.7219 / 0.6365 | +1.10% |
| 336 | 0.7341 / 0.6501 | 0.6588 / 0.5992 | -10.26% |
| 720 | 0.6803 / 0.6373 | 0.6380 / 0.6120 | -6.21% |
| 等权平均 | 0.7235 / 0.6441 | 0.6939 / 0.6251 | -4.09% |

#### ETTh2 鲁棒结果（MSE_norm / MAE_norm）

| Horizon | SRSNet | 鲁棒 HCSRSNet | HCS 对 SRS 的 MSE 变化 |
|---:|---:|---:|---:|
| 96  | 0.9095 / 0.6408 | 0.8212 / 0.6062 | -9.70% |
| 192 | 0.7322 / 0.5788 | 0.6774 / 0.5542 | -7.48% |
| 336 | 0.6127 / 0.5438 | 0.6642 / 0.5671 | +8.40% |
| 720 | 0.5859 / 0.5462 | 0.5972 / 0.5528 | +1.93% |
| 等权平均 | 0.7101 / 0.5774 | 0.6900 / 0.5701 | -2.82% |

#### horizon=192 区间误差（MSE / MAE，保存数组尺度）

| 数据集 | 预测区间 | SRSNet | 鲁棒 HCSRSNet |
|---|---|---:|---:|
| ETTh1 | 1--64 | 10.7916 / 2.1018 | 10.5813 / 2.0862 |
| ETTh1 | 65--128 | 10.4222 / 1.9329 | 10.3959 / 1.9386 |
| ETTh1 | 129--192 | 10.8445 / 1.9815 | 10.8547 / 1.9920 |
| ETTh2 | 1--64 | 30.2995 / 4.1102 | 29.3580 / 4.0084 |
| ETTh2 | 65--128 | 26.4766 / 3.6474 | 27.0197 / 3.5121 |
| ETTh2 | 129--192 | 28.3385 / 3.7166 | 28.5611 / 3.6791 |

#### 四 horizon 平均耗时（秒）

| 数据集 | SRSNet 训练/推理 | 鲁棒 HCSRSNet 训练/推理 |
|---|---:|---:|
| ETTh1 | 146.8 / 3.48 | 1163.6 / 9.78 |
| ETTh2 | 207.7 / 3.48 | 1236.5 / 10.62 |

### 第 4 部分：总结与展望

- 仅总结受控 mixed corruption 下观测到的均值误差变化。
- 限制：单 seed、人工扰动、horizon 间效果不一致、HCS 计算成本较高。
- ETTh1 的 HCS horizon=96 报告早于独立 `robust_val_corruption` 元数据；验证协议无法从报告本身确认，应说明该均值存在协议不确定性。
- 展望：多 seed、多种缺失比例/片段长度/噪声强度、干净与受损测试双报告、同等 corruption augmentation 的 SRSNet 对照、真实设备异常数据。

### 第 5 部分：参考文献

至少包括 SRS 原论文、Informer/ETT 数据基准、PatchTST，以及 patch-level distribution shift 相关工作。所有作者、标题、会议名和年份需核验；正文引用必须能映射到参考文献。

## 3. LaTeX 文件结构与编译要求

```text
report/
├── report_specification.md   # 本文件：报告写作规格，不是报告正文
├── main.tex                  # 仅放导言区、全局设置和 \input 章节命令
├── frontmatter.tex           # 标题、作者占位、摘要、关键词
├── references.bib            # BibLaTeX 文献数据库，由 Biber 处理
└── chapters/
    ├── 01_background.tex
    ├── 02_method_design.tex
    ├── 03_experiments.tex
    ├── 04_results_analysis.tex
    └── 05_conclusion_outlook.tex
```

- 参考文献条目统一放在 `references.bib`，正文用 `\cite{...}` 引用；不要把文献条目写进 `chapters/`。
- `main.tex` 通过 `\addbibresource{references.bib}` 注册文献库，并在章节输入完成后调用 `\printbibliography`；它仍只负责导言区、全文结构和参考文献输出，不放章节正文。
- 使用中文 XeLaTeX 模板；正文分章放在独立 `.tex` 文件，`main.tex` 不直接写章节正文。
- 所有表格使用 `booktabs`，数值精度一致；表题在表格上方。
- 输出总页数不超过 10 页；检查溢出、引用、表格宽度与中文字体。
- 推荐用 `biblatex` + `biber`；从 `report/` 目录编译：

```powershell
xelatex -interaction=nonstopmode -halt-on-error main.tex
biber main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

## 4. 撰写前与交付前检查

- [ ] 清楚区分 clean SRSNet 复现结果与 corrupted-input 鲁棒实验。
- [ ] 标注“归一化 MSE/MAE”和区间数组尺度，避免混用量纲。
- [ ] 说明均值是四个 horizon 等权宏平均。
- [ ] 单 seed 结果只称探索性/初步观察，不写显著性结论。
- [ ] ETTh1 HCS horizon=96 的验证扰动协议标为未核实。
- [ ] 清楚说明鲁棒 HCS 相较 SRSNet 的误差与计算成本权衡。
- [ ] 所有参考文献可检索且与正文引文一致。
