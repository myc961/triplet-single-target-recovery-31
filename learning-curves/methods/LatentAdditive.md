# PerturBench LatentAdditive 的实测、预测与拟合记录

[返回方法索引](../README.md) · [逐靶分数 CSV](../../results/scores-per-target.csv) · [指标公式](../../results/formulas.md)

每行对应同一数据集、三靶组、目标、协议的一个运行。左图每个六边形的颜色表示其中的基因数，虚线表示预测等于实测。图中四项指标与逐靶结果表一致。右图若有竖虚线，表示实际用于产生测试预测的检查点。

## GSE90063

<details>
<summary>第 1 组 · Nfkb1 + Stat1 + Stat3</summary>

[零测分数](../../results/triplets/GSE90063-panel1-zero.md) · [全测分数](../../results/triplets/GSE90063-panel1-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Nfkb1**<br>零测 · 726 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Nfkb1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Nfkb1-zero.svg" width="405" alt="Nfkb1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Nfkb1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Nfkb1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Nfkb1**<br>全测 · 361 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Nfkb1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Nfkb1-full.svg" width="405" alt="Nfkb1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Nfkb1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Nfkb1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Stat1**<br>零测 · 656 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat1-zero.svg" width="405" alt="Stat1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Stat1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Stat1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Stat1**<br>全测 · 326 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat1-full.svg" width="405" alt="Stat1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Stat1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Stat1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Stat3**<br>零测 · 355 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg" width="405" alt="Stat3 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Stat3**<br>全测 · 176 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg" width="405" alt="Stat3 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 2 组 · Nfkb1 + Rel + Stat1</summary>

[零测分数](../../results/triplets/GSE90063-panel2-zero.md) · [全测分数](../../results/triplets/GSE90063-panel2-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Nfkb1**<br>零测 · 726 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Nfkb1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Nfkb1-zero.svg" width="405" alt="Nfkb1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Nfkb1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Nfkb1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Nfkb1**<br>全测 · 361 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Nfkb1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Nfkb1-full.svg" width="405" alt="Nfkb1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Nfkb1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Nfkb1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Rel**<br>零测 · 452 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Rel-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Rel-zero.svg" width="405" alt="Rel 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Rel-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Rel-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Rel**<br>全测 · 224 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Rel-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Rel-full.svg" width="405" alt="Rel 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Rel-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Rel-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Stat1**<br>零测 · 656 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Stat1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Stat1-zero.svg" width="405" alt="Stat1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Stat1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Stat1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Stat1**<br>全测 · 326 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel2/Stat1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel2/Stat1-full.svg" width="405" alt="Stat1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel2/Stat1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel2/Stat1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 3 组 · Nfkb1 + Spi1 + Stat1</summary>

[零测分数](../../results/triplets/GSE90063-panel3-zero.md) · [全测分数](../../results/triplets/GSE90063-panel3-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Nfkb1**<br>零测 · 726 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Nfkb1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Nfkb1-zero.svg" width="405" alt="Nfkb1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Nfkb1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Nfkb1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Nfkb1**<br>全测 · 361 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Nfkb1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Nfkb1-full.svg" width="405" alt="Nfkb1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Nfkb1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Nfkb1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Spi1**<br>零测 · 324 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Spi1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Spi1-zero.svg" width="405" alt="Spi1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Spi1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Spi1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Spi1**<br>全测 · 160 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Spi1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Spi1-full.svg" width="405" alt="Spi1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Spi1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Spi1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Stat1**<br>零测 · 656 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Stat1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Stat1-zero.svg" width="405" alt="Stat1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Stat1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Stat1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Stat1**<br>全测 · 326 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel3/Stat1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel3/Stat1-full.svg" width="405" alt="Stat1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel3/Stat1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel3/Stat1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 4 组 · Maff + Nfkb1 + Stat1</summary>

[零测分数](../../results/triplets/GSE90063-panel4-zero.md) · [全测分数](../../results/triplets/GSE90063-panel4-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Maff**<br>零测 · 250 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Maff-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Maff-zero.svg" width="405" alt="Maff 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Maff-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Maff-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Maff**<br>全测 · 123 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Maff-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Maff-full.svg" width="405" alt="Maff 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Maff-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Maff-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Nfkb1**<br>零测 · 726 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Nfkb1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Nfkb1-zero.svg" width="405" alt="Nfkb1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Nfkb1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Nfkb1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Nfkb1**<br>全测 · 361 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Nfkb1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Nfkb1-full.svg" width="405" alt="Nfkb1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Nfkb1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Nfkb1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Stat1**<br>零测 · 656 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Stat1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Stat1-zero.svg" width="405" alt="Stat1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Stat1-zero.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Stat1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Stat1**<br>全测 · 326 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE90063/panel4/Stat1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE90063/panel4/Stat1-full.svg" width="405" alt="Stat1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE90063/panel4/Stat1-full.svg"><img src="../plots/LatentAdditive/GSE90063/panel4/Stat1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

## GSE211862

<details>
<summary>第 1 组 · Ascl1 + Myod1 + Pou5f1</summary>

[零测分数](../../results/triplets/GSE211862-panel1-zero.md) · [全测分数](../../results/triplets/GSE211862-panel1-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Ascl1**<br>零测 · 172 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Ascl1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Ascl1-zero.svg" width="405" alt="Ascl1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Ascl1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Ascl1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Ascl1**<br>全测 · 86 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Ascl1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Ascl1-full.svg" width="405" alt="Ascl1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Ascl1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Ascl1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Myod1**<br>零测 · 142 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Myod1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Myod1-zero.svg" width="405" alt="Myod1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Myod1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Myod1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Myod1**<br>全测 · 71 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Myod1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Myod1-full.svg" width="405" alt="Myod1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Myod1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Myod1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Pou5f1**<br>零测 · 192 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Pou5f1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Pou5f1-zero.svg" width="405" alt="Pou5f1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Pou5f1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Pou5f1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Pou5f1**<br>全测 · 96 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel1/Pou5f1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel1/Pou5f1-full.svg" width="405" alt="Pou5f1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel1/Pou5f1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel1/Pou5f1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 2 组 · Ascl1 + Hnf1a + Pou5f1</summary>

[零测分数](../../results/triplets/GSE211862-panel2-zero.md) · [全测分数](../../results/triplets/GSE211862-panel2-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Ascl1**<br>零测 · 172 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Ascl1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Ascl1-zero.svg" width="405" alt="Ascl1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Ascl1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Ascl1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Ascl1**<br>全测 · 86 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Ascl1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Ascl1-full.svg" width="405" alt="Ascl1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Ascl1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Ascl1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Hnf1a**<br>零测 · 151 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Hnf1a-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Hnf1a-zero.svg" width="405" alt="Hnf1a 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Hnf1a-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Hnf1a-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Hnf1a**<br>全测 · 75 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Hnf1a-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Hnf1a-full.svg" width="405" alt="Hnf1a 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Hnf1a-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Hnf1a-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Pou5f1**<br>零测 · 192 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Pou5f1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Pou5f1-zero.svg" width="405" alt="Pou5f1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Pou5f1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Pou5f1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Pou5f1**<br>全测 · 96 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel2/Pou5f1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel2/Pou5f1-full.svg" width="405" alt="Pou5f1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel2/Pou5f1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel2/Pou5f1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 3 组 · Hnf1a + Myod1 + Pou5f1</summary>

[零测分数](../../results/triplets/GSE211862-panel3-zero.md) · [全测分数](../../results/triplets/GSE211862-panel3-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Hnf1a**<br>零测 · 151 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Hnf1a-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Hnf1a-zero.svg" width="405" alt="Hnf1a 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Hnf1a-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Hnf1a-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Hnf1a**<br>全测 · 75 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Hnf1a-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Hnf1a-full.svg" width="405" alt="Hnf1a 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Hnf1a-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Hnf1a-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Myod1**<br>零测 · 142 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Myod1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Myod1-zero.svg" width="405" alt="Myod1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Myod1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Myod1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Myod1**<br>全测 · 71 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Myod1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Myod1-full.svg" width="405" alt="Myod1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Myod1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Myod1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Pou5f1**<br>零测 · 192 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Pou5f1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Pou5f1-zero.svg" width="405" alt="Pou5f1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Pou5f1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Pou5f1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Pou5f1**<br>全测 · 96 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel3/Pou5f1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel3/Pou5f1-full.svg" width="405" alt="Pou5f1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel3/Pou5f1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel3/Pou5f1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>

<details>
<summary>第 4 组 · Ascl1 + Hnf1a + Myod1</summary>

[零测分数](../../results/triplets/GSE211862-panel4-zero.md) · [全测分数](../../results/triplets/GSE211862-panel4-full.md)

| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |
| --- | --- | --- |
| **Ascl1**<br>零测 · 172 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Ascl1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Ascl1-zero.svg" width="405" alt="Ascl1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Ascl1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Ascl1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Ascl1**<br>全测 · 86 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Ascl1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Ascl1-full.svg" width="405" alt="Ascl1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Ascl1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Ascl1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Hnf1a**<br>零测 · 151 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Hnf1a-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Hnf1a-zero.svg" width="405" alt="Hnf1a 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Hnf1a-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Hnf1a-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Hnf1a**<br>全测 · 75 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Hnf1a-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Hnf1a-full.svg" width="405" alt="Hnf1a 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Hnf1a-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Hnf1a-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
| **Myod1**<br>零测 · 142 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Myod1-zero.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Myod1-zero.svg" width="405" alt="Myod1 零测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Myod1-zero.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Myod1-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **Myod1**<br>全测 · 71 个测试细胞 | <a href="../prediction-plots/LatentAdditive/GSE211862/panel4/Myod1-full.svg"><img src="../prediction-plots/LatentAdditive/GSE211862/panel4/Myod1-full.svg" width="405" alt="Myod1 全测 实测与预测"></a> | <a href="../plots/LatentAdditive/GSE211862/panel4/Myod1-full.svg"><img src="../plots/LatentAdditive/GSE211862/panel4/Myod1-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |

</details>
