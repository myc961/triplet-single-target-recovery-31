# 31 种方法如何接入三靶恢复任务

两个数据集各自运行。GSE90063 使用未刺激的 BMDC，按捕获批次匹配训练阴性对照，在全库归一化后读取 2,000 个评估基因。GSE211862 使用 48 小时、重复 1 的过表达数据，匹配仅有报告载体的训练对照，在评估面板内归一化。各法用三靶标签或对应的摘要特征表示真实组合。每个三靶组轮流查询三个单靶；全测可观察目标单靶的训练行。需要验证选点的方法可读取该条件的验证行。MapPFN 和 TabPFNv2 使用训练数据为冻结模型构造推断上下文。测试行单独保留。[冻结划分](../protocol/README.md) · [原论文与成绩](../results/README.md)

## SAMS-VAE

输入整数计数和三靶多热条件。使用原 library-NB、相关 guide 与稀疏加性扰动，分别模拟只开 A 和全关状态。全测把目标单靶验证行加入原选点路径。

[任务适配代码](fit_native_vae.py)。全测和零测命令见[训练入口](README.md)。

## CRADLE-VAE

输入计数、三靶条件和质控标签。反事实参照从本折训练行构造，测试前从同样的良好质量状态模拟 A 与对照。

[任务适配代码](cradle_adapter.py)。全测和零测命令见[训练入口](README.md)。

## PerturbedVAE

复用原模型的重建、两个 KL 项、基础状态对齐及条件矩阵稀疏约束。三靶位置可同时开启，按训练对照生成配对预测，全测各折在预设 150 轮内选验证最优。

[任务适配代码](fit_pvae.py)。全测和零测命令见[训练入口](README.md)。

## CellCap

保留 50 个反应程序、负二项分布和对抗目标。用组合条件和捕获批次构造输入，从匹配训练对照生成 A 与对照。

[任务适配代码](fit_cellcap_long.py)。全测和零测命令见[训练入口](README.md)。

## scDisInFact

每个靶点以独立的二元条件输入，保留共享及条件专属潜变量和原优化过程。使用 predict_counts 查询单靶；部分全测折使用配套 CPU 入口。

[任务适配代码](fit_scdis_long.py)。全测和零测命令见[训练入口](README.md)。

## PerturBench LatentAdditive

同批次对照及多个靶点的扰动表示在潜空间组合，解码重建表达。全测保留相同作者网络与验证选点。

[任务适配代码](latent.py)。全测和零测命令见[训练入口](README.md)。

## scLAMBDA

用人鼠同源映射给组合成员提供 GenePT 向量，保留原 Net、互信息估计和重建损失。全测训练和验证纳入目标单靶细胞。

[任务适配代码](sclambda_adapter.py)。全测和零测命令见[训练入口](README.md)。

## Scouter

用 GenePT 向量编码各真实组合成员，与训练对照一起输入作者网络；沿用方向敏感损失。

[任务适配代码](scouter_adapter.py)。全测和零测命令见[训练入口](README.md)。

## Set Transformer

以靶点集合为输入，预测相对对照的 2000 维条件均值效应。保留 SAB 和 PMA，交换靶点顺序时保持集合表示。

[任务适配代码](sets.py)。全测和零测命令见[训练入口](README.md)。

## Janossy Pooling

作者 LSTM 读取组合中靶点的排列，预测时枚举和平均排列效应；目标为条件均值变化。

[任务适配代码](sets.py)。全测和零测命令见[训练入口](README.md)。

## NAM

每个扰动开关对应一个 ExU 分支，把多输出贡献相加，预测每个评估基因的平均效应。

[任务适配代码](sets.py)。全测和零测命令见[训练入口](README.md)。

## BITS

用训练条件均值和方差拟合三靶布尔交互规则，由树桩提升估计未见单靶；全测的目标单靶可参与拟合。

[任务适配代码](experiments/zero_round_1/kernels/fit_bits.py)。全测和零测命令见[训练入口](README.md)。

## EpiK

对八个多热条件用二元位点变化定义 Connectedness 核。高斯过程由训练条件均值和不确定性共享信息。

[任务适配代码](experiments/zero_round_1/kernels/fit_kernels.py)。全测和零测命令见[训练入口](README.md)。

## EpistasisEB

依照 LER 先验，由训练条件的多个 RNA 读数估计位点间互作核，补出目标单靶效应。

[任务适配代码](experiments/zero_round_1/kernels/fit_kernels.py)。全测和零测命令见[训练入口](README.md)。

## KAN

替代残差回归头，使输入特征通过样条边函数。训练标签来自当前折的可见单靶效应。

[任务适配代码](experiments/zero_round_1/neural/run.py)。全测和零测命令见[训练入口](README.md)。

## Mamba-2

把同一基因在不同扰动条件中的训练证据按固定顺序组织成序列，Mamba-2 读取序列并输出目标效应校正。

[任务适配代码](experiments/zero_round_1/neural/run.py)。全测和零测命令见[训练入口](README.md)。

## MapPFN

冻结作者权重，以当前折可见训练细胞形成上下文。2,000 个基因分窗推断，GSE211862 缺失靶点表达的专用位置仅传入处理标签。

[任务适配代码](experiments/zero_round_1/pfn/map_adapter.py)。全测和零测命令见[训练入口](README.md)。

## ModernNCA

用神经特征空间检索当前折可见单靶的参考行，按邻居权重估计目标基因的效应校正。

[任务适配代码](experiments/zero_round_1/neural/run.py)。全测和零测命令见[训练入口](README.md)。

## TabM

把组合差和训练对照统计整理成表格，同一模型的多个 MLP 分支输出残差，最后集成。

[任务适配代码](experiments/zero_round_1/neural/run.py)。全测和零测命令见[训练入口](README.md)。

## TabPFNv2

训练可见单靶的差分特征与已知效应构成上下文，冻结作者权重预测目标基因；本地无梯度训练。

[任务适配代码](experiments/zero_round_1/pfn/tab_adapter.py)。全测和零测命令见[训练入口](README.md)。

## xRFM

用当前折的可见单靶构造校正标签，在核回归前学习局部特征度量；训练外的目标单靶不用于选点。

[任务适配代码](experiments/zero_round_1/kernels/fit_xrfm.py)。全测和零测命令见[训练入口](README.md)。

## TabR

以差分和训练对照特征构造回归行，检索训练侧相似基因行并读入邻居标签辅助预测。

[任务适配代码](experiments/zero_round_2/tabular/run.py)。全测和零测命令见[训练入口](README.md)。

## RealMLP

以训练条件的表格化描述为输入，沿用预调配置的 RealMLP-TD-S 分支回归表达变化。

[任务适配代码](experiments/zero_round_2/tabular/run.py)。全测和零测命令见[训练入口](README.md)。

## GRANDE

对每个训练侧基因行构造条件特征，用梯度训练的硬分裂树集成预测目标效应。

[任务适配代码](experiments/zero_round_2/tabular/run.py)。全测和零测命令见[训练入口](README.md)。

## Polynormer

把对照和各扰动编码成八节点条件图，用局部至全局注意力在条件之间共享信息。图节点代表测量条件。

[任务适配代码](experiments/zero_round_2/graph/train_graph.py)。全测和零测命令见[训练入口](README.md)。

## CHAT-GNN

仍使用八节点条件图，以特征通道注意力对不同邻居的信息加权，输出各条件效应。

[任务适配代码](experiments/zero_round_2/graph/train_graph.py)。全测和零测命令见[训练入口](README.md)。

## TaylorNet

在八节点条件图上，以 Taylor 多项式图滤波聚合一跳及多跳条件信息后预测目标节点。

[任务适配代码](experiments/zero_round_2/graph/train_graph.py)。全测和零测命令见[训练入口](README.md)。

## ReMasker

本机按论文的掩码自编码思路实现补全模型。把扰动条件视为表达表格的列，人工遮住训练可见条目进行自监督训练，零测查询隐藏单靶列。

[任务适配代码](experiments/zero_round_2/impute/run_imputers.py)。全测和零测命令见[训练入口](README.md)。

## PMAE

本机按论文思路实现 MLP-Mixer，按观测比例构造训练掩码，用于补全目标扰动条件。

[任务适配代码](experiments/zero_round_2/impute/run_imputers.py)。全测和零测命令见[训练入口](README.md)。

## TabINR

本机实现论文的行列嵌入和隐式神经表示思路。用表达表格的行索引和扰动条件索引构造潜在表示，拟合能查询目标单靶表达效应的神经函数。

[任务适配代码](experiments/zero_round_2/impute/run_imputers.py)。全测和零测命令见[训练入口](README.md)。

## xLSTM-mLSTM

按固定次序读取组合与对照的表达上下文，用作者 mLSTM 矩阵记忆单元产生目标效应修正。

[任务适配代码](experiments/zero_round_2/xlstm/run.py)。全测和零测命令见[训练入口](README.md)。

## 初始十一种方法的实现背景

逐数据集接法见[原有十一种方法的设计说明](https://github.com/myc961/triplet-single-target-recovery/blob/main/training/ADAPTATIONS.md)。其中的少测表属于旧实验。新项目用零测与全测评分。
