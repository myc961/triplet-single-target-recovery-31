# 按数据集汇总实验结果

[31 种方法总表](../README.md#31-种方法总表) · [按方法查看结果图和训练曲线](../learning-curves/README.md) · [完整四项指标 CSV](scores-summary.csv)

每个数据集使用四组三靶组合。组内三个靶点轮流恢复并分别评分，组内三靶等权平均，再对四组等权平均。

零测沿用 GitHub 冻结划分，目标单靶细胞全部退出训练和验证。全测将对照和各扰动条件分别按 70%／15%／15% 划分，使用目标单靶的训练细胞。两套协议的单靶测试细胞不同，测试样本变化也会影响两套成绩之间的分差。

## 同一数据集与协议内的模型和基线

每行根据未取整的 ATE-Pearson 选出模型和简单基线，ATE-R² 来自各自同一条记录。最后一列统计 Pearson 严格超过该基线的模型数。

| 数据集与协议 | 模型 | 模型 ATE-Pearson | 模型 ATE-R² | 简单基线 | 基线 ATE-Pearson | 基线 ATE-R² | Pearson 差值 | 超基线模型数 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| GSE90063 零测 | [ReMasker](../learning-curves/methods/ReMasker.md#gse90063) | 0.7284 | 0.3150 | 训练条件平均效应 | 0.6321 | -0.1401 | +0.0963 | 12/31 |
| GSE90063 全测 | [BITS](../learning-curves/methods/BITS.md#gse90063) | 0.6563 | 0.4099 | 可见单靶训练均值 | 0.6212 | 0.3503 | +0.0352 | 12/31 |
| GSE211862 零测 | [PerturBench LatentAdditive](../learning-curves/methods/LatentAdditive.md#gse211862) | 0.6381 | 0.3361 | 双靶减搭档 | 0.5584 | 0.2261 | +0.0798 | 17/31 |
| GSE211862 全测 | [EpiK](../learning-curves/methods/EpiK.md#gse211862) | 0.8143 | 0.6864 | 可见单靶训练均值 | 0.8111 | 0.6692 | +0.0032 | 2/31 |

![按数据集比较零测与全测各自第一的模型和简单基线](../gallery/figures/06_dataset_summary.png)

## GSE90063

[零测完整拼图](../learning-curves/montages/GSE90063/zero/README.md) · [全测完整拼图](../learning-curves/montages/GSE90063/full/README.md) · [按靶点查看 GSE90063 的结果图和训练曲线](../learning-curves/by-dataset/GSE90063/README.md)

<a href="../learning-curves/montages/GSE90063/zero/README.md"><img src="../learning-curves/montages/GSE90063/zero/preview.png" width="400" alt="GSE90063 零测拼图"></a> <a href="../learning-curves/montages/GSE90063/full/README.md"><img src="../learning-curves/montages/GSE90063/full/preview.png" width="400" alt="GSE90063 全测拼图"></a>

使用未刺激的小鼠骨髓来源树突细胞。[Stat3 四方法结果和同次训练曲线](../learning-curves/stat3.md)

- 第 1 组 **Nfkb1 + Stat1 + Stat3**　[零测结果](triplets/GSE90063-panel1-zero.md) · [全测结果](triplets/GSE90063-panel1-full.md)
- 第 2 组 **Nfkb1 + Rel + Stat1**　[零测结果](triplets/GSE90063-panel2-zero.md) · [全测结果](triplets/GSE90063-panel2-full.md)
- 第 3 组 **Nfkb1 + Spi1 + Stat1**　[零测结果](triplets/GSE90063-panel3-zero.md) · [全测结果](triplets/GSE90063-panel3-full.md)
- 第 4 组 **Maff + Nfkb1 + Stat1**　[零测结果](triplets/GSE90063-panel4-zero.md) · [全测结果](triplets/GSE90063-panel4-full.md)

## GSE211862

[零测完整拼图](../learning-curves/montages/GSE211862/zero/README.md) · [全测完整拼图](../learning-curves/montages/GSE211862/full/README.md) · [按靶点查看 GSE211862 的结果图和训练曲线](../learning-curves/by-dataset/GSE211862/README.md)

<a href="../learning-curves/montages/GSE211862/zero/README.md"><img src="../learning-curves/montages/GSE211862/zero/preview.png" width="400" alt="GSE211862 零测拼图"></a> <a href="../learning-curves/montages/GSE211862/full/README.md"><img src="../learning-curves/montages/GSE211862/full/preview.png" width="400" alt="GSE211862 全测拼图"></a>

使用 48 小时的小鼠胚胎成纤维细胞，重复 1。[Myod1 结果示例](../sams-vae/README.md)

- 第 1 组 **Ascl1 + Myod1 + Pou5f1**　[零测结果](triplets/GSE211862-panel1-zero.md) · [全测结果](triplets/GSE211862-panel1-full.md)
- 第 2 组 **Ascl1 + Hnf1a + Pou5f1**　[零测结果](triplets/GSE211862-panel2-zero.md) · [全测结果](triplets/GSE211862-panel2-full.md)
- 第 3 组 **Hnf1a + Myod1 + Pou5f1**　[零测结果](triplets/GSE211862-panel3-zero.md) · [全测结果](triplets/GSE211862-panel3-full.md)
- 第 4 组 **Ascl1 + Hnf1a + Myod1**　[零测结果](triplets/GSE211862-panel4-zero.md) · [全测结果](triplets/GSE211862-panel4-full.md)

[数据、标签与划分](../protocol/README.md) · [指标和基线公式](formulas.md) · [本机结果核验](../VERIFICATION.md)
