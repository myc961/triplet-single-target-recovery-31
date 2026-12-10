# 三靶组合恢复单靶效应的 31 种方法

**Single-target recovery from combinatorial perturbations.** 在 GSE90063 和 GSE211862 中，从已测组合推断单独施加某个靶点时的 RNA 表达变化。两个数据集各选四组三靶，每个靶点轮流评分。本仓库汇总 **31 种方法、1,488 项模型评分**。

[按数据集汇总](results/dataset-summary.md) ｜ [四项指标完整 CSV](results/scores-summary.csv) ｜ [逐组合、逐靶结果](results/triplets/README.md) ｜ [结果图与训练曲线](learning-curves/README.md) ｜ [数据及划分](protocol/README.md) ｜ [Word 总表](results/31-method-report.docx)

## 31 种方法总表


方法按 GSE90063 零测 ATE-Pearson 从高到低排序。浅青底色标记后来加入的 20 种方法。四列均为每个数据集和协议的平均 ATE-Pearson。

| 排名 | 方法与原论文 | 期刊／会议及年份 | 原论文任务 | 原论文输入 | 原论文输出 | 模型架构与创新 | GSE90063 零测 ↑ | GSE90063 全测 ↑ | GSE211862 零测 ↑ | GSE211862 全测 ↑ |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | ![ReMasker](results/badges/ReMasker.svg)<br>[ReMasker: Imputing Tabular Data with Masked Autoencoding](https://proceedings.iclr.cc/paper_files/paper/2024/hash/258d234a229d1612a565f9d9a63e3e80-Abstract-Conference.html) | ICLR 2024 | 利用部分可见的表格数据恢复缺失值。 | 有缺失值的表格、原始缺失掩码和额外训练掩码。 | 表格缺失单元格的估计值。 | Transformer 掩码自编码器。从已观测元素再随机遮挡一部分，以重建这些已知答案训练。 | 0.7284 | 0.6340 | 0.3557 | 0.5289 |
| 2 | ![PMAE](results/badges/PMAE.svg)<br>[To Predict or Not to Predict? Proportionally Masked Autoencoders for Tabular Data Imputation](https://ojs.aaai.org/index.php/AAAI/article/view/33967) | AAAI 2025 | 考虑不同特征的缺失比例，改善表格补全。 | 有缺失项的表格和列的缺失情况。 | 缺失单元格的预测值与插补后的表格。 | 比例掩码自编码器。根据观测与缺失比例设置训练掩码，本机按论文思路实现 MLP-Mixer，用于补全七种非对照扰动条件。 | 0.7273 | 0.6347 | 0.5509 | 0.6231 |
| 3 | ![TabINR](results/badges/TabINR.svg)<br>[TabINR: An Implicit Neural Representation Framework for Tabular Data Imputation](https://arxiv.org/abs/2510.01136) | arXiv 2025<br>预印本 | 把带缺值的表格视为可由神经函数重建的对象。 | 表格观测条目及其行、列标识。 | 查询行列位置得到的单元值，包括缺失项。 | 隐式神经表示。将行与列的潜在表示送进神经函数，学习从坐标到单元格数值的映射。 | 0.7262 | 0.6337 | 0.4353 | 0.5043 |
| 4 | ![Polynormer](results/badges/Polynormer.svg)<br>[Polynormer: Polynomial-Expressive Graph Transformer in Linear Time](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ff87ac8f2f86bd471e25bed6eb69d77-Abstract-Conference.html) | ICLR 2024 | 让图模型既能汇集全图信息，又能控制计算量。 | 图结构、节点特征及已有节点标签。 | 节点类别或节点表示。 | 图 Transformer。用局部到全局的线性注意力学习高阶等变多项式关系。 | 0.7140 | 0.6286 | 0.6318 | 0.6538 |
| 5 | ![CHAT-GNN](results/badges/CHAT-GNN.svg)<br>[Channel-Attentive Graph Neural Networks](https://ieeexplore.ieee.org/document/10884168) | IEEE ICDM 2024 | 减少图神经网络反复传递信息时把不同节点表示变得过于相似的问题。 | 带特征和训练标签的图节点及其连接。 | 节点类别及学习得到的节点表示。 | 通道注意力图神经网络。对每个邻居的各个特征通道分别学习信息权重。 | 0.7128 | 0.6261 | 0.6342 | 0.6384 |
| 6 | ![TaylorNet](results/badges/TaylorNet.svg)<br>[TaylorNet: A novel approach for spectral filter learning on graph data](https://doi.org/10.1016/j.neucom.2024.128358) | Neurocomputing<br>2024 | 在图上高效学习用于预测的频域滤波器。 | 图的边、节点特征与标签。 | 经图滤波的节点表示及分类结果。 | 谱图神经网络。用归一化图拉普拉斯的可学习 Taylor 多项式构成滤波器。 | 0.7103 | 0.6226 | 0.5954 | 0.5978 |
| 7 | ![RealMLP](results/badges/RealMLP.svg)<br>[Better by default: Strong pre-tuned MLPs and boosted trees on tabular data](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2ee1c87245956e3eaa71aaba5f5753eb-Abstract-Conference.html) | NeurIPS 2024 | 建立调参成本较低、能跨多种表格数据使用的强基线。 | 表格特征及分类、回归标签。 | 预测类别或数值，并报告预调配置的跨数据集性能。 | 预调 MLP。本机使用 RealMLP 分支。原文的贡献集中在特征处理、层参数化与训练配置的系统优化。 | 0.7080 | 0.6268 | 0.6000 | 0.7472 |
| 8 | ![TabR](results/badges/TabR.svg)<br>[TabR: Tabular Deep Learning Meets Nearest Neighbors](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html) | ICLR 2024 | 让表格预测网络利用相似训练样本的现成答案。 | 表格特征、训练样本标签及待预测样本。 | 检索辅助的分类或回归值。 | 检索增强的深度表格模型。在学习出的特征空间检索近邻，并用邻居标签与表示辅助预测。 | 0.7059 | 0.6259 | 0.4739 | 0.7384 |
| 9 | ![xLSTM（mLSTM）](results/badges/xLSTM-mLSTM.svg)<br>[xLSTM: Extended Long Short-Term Memory](https://papers.nips.cc/paper_files/paper/2024/hash/c2ce2f2701c10a2b2f2ea0bfa43cfaa3-Abstract-Conference.html) | NeurIPS 2024 | 提高循环网络处理长序列和回忆关联信息的能力。 | 语言 token 流和合成关联记忆序列。 | 下一个 token 或关联查询的预测答案。 | 扩展 LSTM。原论文引入指数门控和新的记忆结构，本机使用含矩阵记忆的 mLSTM 分支。 | 0.7058 | 0.6211 | 0.5830 | 0.6409 |
| 10 | ![GRANDE](results/badges/GRANDE.svg)<br>[GRANDE: Gradient-Based Decision Tree Ensembles for Tabular Data](https://proceedings.iclr.cc/paper_files/paper/2024/hash/109cf25cbc36037deecdbeabfa199956-Abstract-Conference.html) | ICLR 2024 | 用梯度方法训练表格预测的硬分裂决策树集成。 | 表格特征与监督标签。 | 由多棵树组合得到的分类或回归结果。 | 梯度训练的硬分裂树集成。让树的分裂与集成预测参与端到端训练。 | 0.7012 | 0.6201 | 0.5431 | 0.6369 |
| 11 | **PerturBench LatentAdditive**<br>[PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis](https://papers.nips.cc/paper_files/paper/2025/hash/8aee537279a66ced96319dfca3c00002-Abstract-Datasets_and_Benchmarks_Track.html) | NeurIPS 2025<br>数据集与基准赛道 | 在统一框架中比较多种细胞扰动预测模型，LatentAdditive 是其中一个基准。 | 对照细胞表达、药物或基因扰动标签及细胞背景。 | 基准模型输出扰动后表达，论文比较多种任务上的预测质量。 | 潜空间加性编码器—解码器。分别编码对照与扰动，在潜空间相加再解码。论文贡献还包括统一评测。 | 0.6797 | 0.6270 | 0.6381 | 0.8064 |
| 12 | **scLAMBDA**<br>[Modeling and predicting single-cell multi-gene perturbation responses with scLAMBDA](https://pmc.ncbi.nlm.nih.gov/articles/PMC11643044/) | bioRxiv 2024<br>预印本 | 利用靶基因语义预测单基因与多基因扰动反应。 | Perturb-seq 表达、扰动标签和预训练基因嵌入。 | 指定单靶或组合扰动后的单细胞表达分布。 | 条件 VAE 加基因语义表示。用互信息约束分离基础状态和扰动信息，组合基因用共享语义空间表示。 | 0.6677 | 0.6408 | 0.6345 | 0.8003 |
| 13 | ![EpistasisEB](results/badges/EpistasisEB.svg)<br>[Inference of fitness landscapes with heterogeneous patterns of epistasis across sites](https://doi.org/10.64898/2026.06.25.734428) | bioRxiv 2026<br>预印本 | 估计不同位点之间强弱不同的相互作用，以重建适应度景观。 | 部分基因型或分子序列及实测适应度等表型。 | 未测基因型的表型及推断出的位点互作结构。 | 经验贝叶斯高斯过程。本机采用原论文的局部上位性回归（LER）先验，允许位点对的互作强度不同。 | 0.6299 | 0.5838 | 0.5606 | 0.8125 |
| 14 | ![EpiK](results/badges/EpiK.svg)<br>[Learning sequence-function relationships with scalable, interpretable Gaussian processes](https://doi.org/10.7554/eLife.108964) | eLife 2025<br>同行评议预印本 | 从部分序列实验估计突变如何共同影响功能。 | 带实测功能的 DNA 或蛋白质序列及相应表型。 | 未测序列的功能预测与不确定性。 | 高斯过程。可解释的序列核学习不同位点对序列相似度的贡献，并提供可扩展的拟合方法。 | 0.6217 | 0.6386 | 0.6286 | 0.8143 |
| 15 | ![BITS](results/badges/BITS.svg)<br>[Boosting interaction tree stumps for modeling interactions](https://doi.org/10.1016/j.csda.2025.108247) | Comput. Stat. & Data Anal. 2026<br>2025 在线 | 在预测时同时识别哪些变量组合具有交互作用。 | 有监督的表格数据，包含分子分类等示例。 | 分类或回归预测及选出的交互规则。 | 梯度提升树方法。提升过程直接选择可解释的多变量组合规则，由浅层树桩累加。 | 0.6020 | 0.6563 | 0.6069 | 0.8026 |
| 16 | **CRADLE-VAE**<br>[Cradle-VAE: Enhancing Single-Cell Gene Perturbation Modeling with Counterfactual Reasoning-based Artifact Disentanglement](https://ojs.aaai.org/index.php/AAAI/article/view/33695) | AAAI 2025 | 把测序质量相关的伪影与真实扰动效应分开。 | Perturb-seq RNA 计数、靶点标签、由测序质量指标得到的标签。 | 指定扰动与质量条件的模拟表达和平均扰动效应。 | 解耦 VAE。加上质量相关伪影潜变量和反事实约束，使扰动效应较少受技术质量变化影响。 | 0.5589 | 0.5273 | 0.5850 | 0.7389 |
| 17 | **Janossy Pooling**<br>[Janossy Pooling: Learning Deep Permutation-Invariant Functions for Variable-Size Inputs](https://openreview.net/forum?id=BJluy2RcFm) | ICLR 2019 | 让可以处理顺序的网络也能为可变大小的无序集合做预测。 | 可变长度整数集合或图节点邻域。 | 集合统计值或用于图下游任务的邻域表示。 | 排列平均池化。对有序网络读入的多种排列取平均，可用有限阶交互或抽样降低计算量。 | 0.5564 | 0.6046 | 0.6351 | 0.8091 |
| 18 | **Set Transformer**<br>[Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html) | ICML 2019 | 学习无序集合的特征以及集合元素之间的相互作用。 | 无序数字集合、图像实例特征或聚类点集等。 | 集合统计值、图像包分类或聚类相关输出。 | 集合 Transformer。用自注意力编码集合，再用注意力池化产生对排列顺序不敏感的输出。 | 0.5077 | 0.6031 | 0.6185 | 0.8086 |
| 19 | **Scouter**<br>[Scouter predicts transcriptional responses to genetic perturbations with large language model embeddings](https://www.nature.com/articles/s43588-025-00912-8) | Nat. Comput. Sci. 2026<br>2025 在线 | 同一细胞背景下，用少量已测扰动训练，推断未测单靶或双靶的转录响应。 | 对照和扰动细胞表达、基于基因描述生成的 GenePT 向量。 | 未知单靶或双靶扰动后的表达与变化量。 | 压缩器—生成器式神经网络。用语言模型基因嵌入作为靶点信息，可为功能图未覆盖的基因提供表示。 | 0.4369 | 0.5365 | 0.4977 | 0.5784 |
| 20 | **SAMS-VAE**<br>[Modelling Cellular Perturbations with the Sparse Additive Mechanism Shift Variational Autoencoder](https://papers.neurips.cc/paper_files/paper/2023/hash/0001ca33ba34ce0351e4612b744b3936-Abstract-Conference.html) | NeurIPS 2023 | 从单细胞实验学习各扰动的作用，并预测缺少测量的组合。 | 单细胞 RNA 计数、扰动标签和对照。 | 扰动后模拟表达、平均扰动效应及靶点对应的潜在变化。 | 稀疏加性 VAE。每个扰动只改变少数潜在维度，组合可叠加各自的潜在偏移。 | 0.2928 | 0.3480 | 0.5588 | 0.6244 |
| 21 | **scDisInFact**<br>[scDisInFact: disentangled learning for integration and prediction of multi-batch multi-condition single-cell RNA-sequencing data](https://www.nature.com/articles/s41467-024-45227-w) | Nature Communications 2024 | 整合多批次、多条件的单细胞数据，并预测没测到的条件。 | scRNA-seq 表达、批次及多个实验或表型条件标签。 | 整合后的细胞表示、条件相关基因和新条件的表达预测。 | 解耦生成模型。用独立潜变量学习共享细胞状态与各条件特有变化，同时考虑批次。 | 0.2491 | 0.3060 | 0.5596 | 0.6693 |
| 22 | ![xRFM](results/badges/xRFM.svg)<br>[xRFM: Accurate, scalable, and interpretable feature learning models for tabular data](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ecbc5963c05a83e07404c028b55b29bc-Abstract-Conference.html) | ICLR 2026 | 使带特征学习的核方法能适配更大、结构更复杂的表格数据。 | 表格特征与分类或回归标签。 | 类别或回归值，以及局部学到的特征相关性。 | 递归特征机器加树划分。用平均梯度外积更新局部核度量，以树结构划分拟合区域。 | 0.2082 | 0.4193 | 0.5498 | 0.6914 |
| 23 | ![Mamba-2](results/badges/Mamba-2.svg)<br>[Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://proceedings.mlr.press/v235/dao24a.html) | ICML 2024 | 提高长序列处理效率，同时保留序列预测能力。 | 语言 token 序列及合成关联记忆序列。 | 下一个 token 或对给定查询的检索答案。 | 选择性状态空间模型。利用结构化状态空间对偶性，借助分块矩阵计算高效处理序列。 | 0.1746 | 0.4468 | 0.2571 | 0.7306 |
| 24 | ![TabPFNv2](results/badges/TabPFNv2.svg)<br>[Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | Nature 2025 | 利用预训练模型快速预测小表格数据集的未知标签。 | 已知标签的表格样本及查询行，预训练使用合成任务。 | 分类概率或回归预测分布。 | 表格基础 Transformer。用合成任务预训练，把当前任务的特征和已知标签一起作为上下文。 | 0.1736 | 0.1670 | 0.5127 | 0.5636 |
| 25 | **NAM**<br>[Neural Additive Models: Interpretable Machine Learning with Neural Nets](https://papers.neurips.cc/paper_files/paper/2021/hash/251bd0442dfcc53b5a761e050f8022b8-Abstract.html) | NeurIPS 2021 | 在表格预测中保留各输入特征的可解释贡献。 | 表格特征以及分类标签或连续响应。 | 类别或回归值，以及逐特征的响应曲线。 | 神经加性模型。每个特征由一个小神经网络建模，模型把各特征的贡献相加。 | 0.1606 | 0.2324 | 0.5819 | 0.6696 |
| 26 | ![ModernNCA](results/badges/ModernNCA.svg)<br>[Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecd294194d5155432aab533f7ce0f6fe-Abstract-Conference.html) | ICLR 2025 | 学习表格样本之间更有用的距离，改进近邻预测。 | 表格特征、具有标签的参考样本和待预测样本。 | 加权参照样本得到的类别或回归值。 | 深度近邻模型。用神经编码器学习距离空间，再按相似度加权带标签的邻居。 | 0.1476 | 0.4240 | 0.4971 | 0.6717 |
| 27 | ![KAN](results/badges/KAN.svg)<br>[KAN: Kolmogorov–Arnold Networks](https://proceedings.iclr.cc/paper_files/paper/2025/hash/afaed89642ea100935e39d39a4da602c-Abstract-Conference.html) | ICLR 2025 | 用可解释的网络逼近复杂多变量函数。 | 数值特征与函数值，包含方程拟合等示例。 | 连续预测值及可检查的函数表示。 | Kolmogorov–Arnold 网络。把可学习的一元函数放在连线上，典型实现用样条表示并可细化网格。 | 0.1450 | 0.4777 | 0.4931 | 0.7138 |
| 28 | **CellCap**<br>[Explainable modeling of single-cell perturbation data using attention and sparse dictionary learning](https://pubmed.ncbi.nlm.nih.gov/40187352/) | Cell Systems 2025 | 解释同一个扰动为什么会在不同起始细胞状态中产生不同响应。 | 带扰动或对照标签的单细胞表达，另用模拟数据检验可解释性。 | 细胞状态依赖的响应，以及相应的基因表达程序。 | 深度生成模型加注意力和稀疏字典。由起始细胞状态调节扰动调用哪些共享表达程序。 | 0.0797 | 0.0746 | 0.5744 | 0.6807 |
| 29 | ![MapPFN](results/badges/MapPFN.svg)<br>[MapPFN: Learning Causal Perturbation Maps in Context](https://arxiv.org/abs/2601.21092) | NeurIPS 2026 接收<br>arXiv 2026 | 根据上下文中的部分干预实验，推断其他干预下的响应分布。 | 模拟因果干预任务用于预训练，推断输入含观测或干预样本与查询条件。 | 新干预条件下的联合响应样本。 | 多模态 Transformer（MMDiT）加流匹配。用合成因果任务预训练，预测时读取已有干预上下文。 | 0.0492 | 0.0306 | 0.1617 | 0.1434 |
| 30 | ![TabM](results/badges/TabM.svg)<br>[TabM: Advancing tabular deep learning with parameter-efficient ensembling](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) | ICLR 2025 | 减少训练多个表格模型的参数和计算成本。 | 多种有监督表格数据及相应分类或回归标签。 | 单个网络产生多路预测，集成为类别或连续值。 | 参数共享的 MLP 集成。借助 BatchEnsemble 的变体，让多路预测共享大部分参数。 | 0.0432 | 0.4390 | 0.5166 | 0.6838 |
| 31 | **PerturbedVAE**<br>[What Makes a Representation Good for Single-Cell Perturbation Prediction?](https://proceedings.mlr.press/v306/jiang26ad.html) | ICML 2026 | 研究哪些细胞表征能更好地预测未见扰动条件。 | 单细胞表达、对照及扰动身份，实验包含单靶和组合。 | 预测扰动后表达及其相对对照的响应。 | 解耦 VAE。把基础细胞状态和可组合的扰动表示分开，在同一框架中检验表征约束对预测的影响。 | 0.0078 | 0.0152 | 0.1124 | 0.1941 |

各列最高简单基线 ATE-Pearson 为 GSE90063 零测 训练条件平均效应 0.6321、GSE90063 全测 可见单靶训练均值 0.6212、GSE211862 零测 双靶减搭档 0.5584、GSE211862 全测 可见单靶训练均值 0.8111。

[四项指标汇总 CSV](results/scores-summary.csv) · [八组三靶的逐靶评分](results/triplets/README.md) · [原论文任务核对](results/original-reproduction.md) · [结果索引](results/README.md)


### 怎么读结果

- **零测**沿用上个项目的冻结划分。以 A 为目标时，所有 A 单靶细胞退出训练和验证，用固定留出的 A 单靶细胞评分。
- **全测**将对照与每个扰动条件分别按 **70∶15∶15** 划分。目标单靶的训练细胞可以使用。采用验证选点的方法可以读取目标单靶验证细胞。测试细胞只用于评分。两套协议的目标测试细胞不同。
- **汇总**先平均同组三个靶点，再平均四个三靶组。主表显示全部 2,000 个评估基因的 ATE-Pearson。ATE-R²、Top20 Pearson、Top20 R² 和同协议基线见 [完整分数](results/scores-summary.csv) 与 [指标公式](results/formulas.md)。
- **普通基线**以相同训练数据计算，包括对照零效应、训练条件均值及组合减搭档。全测还计算可见单靶均值。每种方法的适配、选点与训练输入见 [方法和复现入口](training/README.md)。

## 图、数据与复现

- [五图图集](gallery/README.md)覆盖任务、方法思路和三张主要结果图。[五图 PDF](gallery/figures/five_figures.pdf)
- [逐靶结果图与同次运行曲线](learning-curves/README.md)按方法、数据集、三靶组、目标和协议排列。每张预测图标出当折四项分数。冻结权重推断的曲线栏留空。
- [Stat3 四方法结果图](learning-curves/stat3.md)并排展示 GSE90063 第 1 组的实测、预测与对应训练曲线。
- [SAMS-VAE 机制和 Myod1 示例](sams-vae/README.md)把逐基因实测、预测和对应训练记录连在一起。
- [数据与划分](protocol/README.md)提供两套数据的 GEO 来源、冻结划分和本次使用的三靶条件。[恢复方向和各条件细胞数](protocol/directions/README.md)
- [原论文任务复现核对](results/original-reproduction.md)逐项说明本机已运行的原论文任务、与作者报告的差异和可比范围。
- [结果复算及发布核验](VERIFICATION.md)说明公开数据覆盖的范围以及从头训练需要的依赖。

![每组三个靶点轮流预测。零测隐藏目标单靶训练和验证，全测所有条件按 70、15、15 划分](gallery/figures/01_task.png)

### 复算分数与重画图

在仓库根目录执行。复算使用公开的逐基因平均效应向量，无需 GPU。

~~~shell
python -m pip install -r gallery/requirements.txt
python results/verify_scores.py
python gallery/scripts/plot_results.py
python learning-curves/plot_predictions.py
~~~

数据为小鼠单细胞表达。GSE90063 使用未刺激的骨髓来源树突细胞，GSE211862 使用 48 小时的小鼠胚胎成纤维细胞（重复 1）。本项目沿用上一个公开项目的三靶组合与零测划分。[GSE90063 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE90063) · [GSE211862 GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211862) · [上一项目](https://github.com/myc961/triplet-single-target-recovery)
