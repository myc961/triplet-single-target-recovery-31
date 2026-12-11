# 任务与结果图

[下载五图 PDF](figures/five_figures.pdf) · [回到 31 种方法总表](../README.md#31-种方法总表)

## 实测与预测效应

[Stat3 的四模型六边形密度图及对应曲线](../learning-curves/stat3.md) · [31 种方法的逐靶结果和训练曲线](../learning-curves/README.md)

## 三靶轮换和两套划分

![三靶轮换。零测隐藏目标单靶训练与验证，全测是逐条件的 70／15／15](figures/01_task.png)

## 方法思路

![实测条件和对照进入四类模型，最后比较单独施加 A 的预测与实测效应](figures/02_method_families.png)

## 两套数据的 ATE-Pearson

[查看按数据集汇总的最佳模型、基线及逐组结果](../results/dataset-summary.md)

![31 种方法在两套数据上的零测和全测分数，竖虚线标记相同协议下最强的简单基线](figures/03_ate_pearson.png)

同一行的点对应同一种方法。两套协议使用各自留出的测试细胞。模型及基线的四项分数都可在 [完整汇总](../results/scores-summary.csv) 查到。

## Myod1 逐基因预测

![第一组 Myod1 的实测与预测；各小图注出 ATE 和 Top20 的 Pearson 与 R²](figures/04_myod1.png)

使用 GSE211862 第一组的 Myod1 举例。图中四种方法的顺序与 Stat3 图例一致，各面板共用坐标范围和六边形计数色标。对角虚线对应预测效应等于实测效应。逐靶示例结果与总表分数分别计算。[该组的零测得分](../results/triplets/GSE211862-panel1-zero.md) · [该组的全测得分](../results/triplets/GSE211862-panel1-full.md)

## 全基因与 Top20 对效应幅度的拟合

![模型的 ATE-R² 和 Top20 R²，使用保留负值的对称对数坐标](figures/05_r2_tradeoffs.png)

图中 −0.2 到 0.2 使用线性坐标，其他位置按对称对数显示。指标和基线的定义见 [公式](../results/formulas.md)。

从仓库根目录运行 `python gallery/scripts/plot_results.py` 可用公开向量重画各图，并生成同名 SVG。

