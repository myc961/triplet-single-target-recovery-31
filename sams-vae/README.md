# SAMS-VAE 的单靶恢复示例

SAMS-VAE 用一个基础潜变量表示对照状态，为每种扰动学习稀疏的潜空间变化。预测时分别只打开 A 和保持对照，比较解码后的平均表达。

![GSE211862 第一组 Myod1，SAMS-VAE 的零测和全测逐基因结果](../gallery/figures/samsvae_myod1.png)

图中各栏列出独立留出测试的四项指标。六边形颜色显示落入格内的基因数。虚线对应预测等于实测。上方列出全基因和实测效应绝对值最大的 20 个基因的 Pearson 和 R²。

[48 折训练与验证曲线](../learning-curves/methods/SAMS-VAE.md) · [可编辑 SVG](../gallery/figures/samsvae_myod1.svg) · [逐靶结果](../results/triplets/README.md) · [SAMS-VAE 论文](https://papers.neurips.cc/paper_files/paper/2023/hash/0001ca33ba34ce0351e4612b744b3936-Abstract-Conference.html)

