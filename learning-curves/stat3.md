# GSE90063 第 1 组 · Stat3 的实测与预测

[返回方法索引](README.md) · [零测逐靶分数](../results/triplets/GSE90063-panel1-zero.md) · [全测逐靶分数](../results/triplets/GSE90063-panel1-full.md)

上排为零测，下排为全测。两套协议使用各自留出的测试细胞。图中 ATE-P 和 Top20-P 分别对应表中的 ATE-Pearson 和 Top20 Pearson。

![四个方法的 Stat3 实测与预测效应，按零测和全测分别展示](figures/stat3-result-hexbin.png)

## 与同一次运行的曲线对照

| 方法与协议 | 实测与预测效应 | 训练与验证曲线 |
| --- | --- | --- |
| **SAMS-VAE**<br>零测 · 355 个测试细胞 | <a href="prediction-plots/SAMS-VAE/GSE90063/panel1/Stat3-zero.svg"><img src="prediction-plots/SAMS-VAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="Stat3 零测 实测与预测"></a> | <a href="plots/SAMS-VAE/GSE90063/panel1/Stat3-zero.svg"><img src="plots/SAMS-VAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **CRADLE-VAE**<br>零测 · 355 个测试细胞 | <a href="prediction-plots/CRADLE-VAE/GSE90063/panel1/Stat3-zero.svg"><img src="prediction-plots/CRADLE-VAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="Stat3 零测 实测与预测"></a> | <a href="plots/CRADLE-VAE/GSE90063/panel1/Stat3-zero.svg"><img src="plots/CRADLE-VAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **PerturbedVAE**<br>零测 · 355 个测试细胞 | <a href="prediction-plots/PerturbedVAE/GSE90063/panel1/Stat3-zero.svg"><img src="prediction-plots/PerturbedVAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="Stat3 零测 实测与预测"></a> | <a href="plots/PerturbedVAE/GSE90063/panel1/Stat3-zero.svg"><img src="plots/PerturbedVAE/GSE90063/panel1/Stat3-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **PerturBench LatentAdditive**<br>零测 · 355 个测试细胞 | <a href="prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg"><img src="prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg" width="405" alt="Stat3 零测 实测与预测"></a> | <a href="plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg"><img src="plots/LatentAdditive/GSE90063/panel1/Stat3-zero.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **SAMS-VAE**<br>全测 · 176 个测试细胞 | <a href="prediction-plots/SAMS-VAE/GSE90063/panel1/Stat3-full.svg"><img src="prediction-plots/SAMS-VAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="Stat3 全测 实测与预测"></a> | <a href="plots/SAMS-VAE/GSE90063/panel1/Stat3-full.svg"><img src="plots/SAMS-VAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **CRADLE-VAE**<br>全测 · 176 个测试细胞 | <a href="prediction-plots/CRADLE-VAE/GSE90063/panel1/Stat3-full.svg"><img src="prediction-plots/CRADLE-VAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="Stat3 全测 实测与预测"></a> | <a href="plots/CRADLE-VAE/GSE90063/panel1/Stat3-full.svg"><img src="plots/CRADLE-VAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **PerturbedVAE**<br>全测 · 176 个测试细胞 | <a href="prediction-plots/PerturbedVAE/GSE90063/panel1/Stat3-full.svg"><img src="prediction-plots/PerturbedVAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="Stat3 全测 实测与预测"></a> | <a href="plots/PerturbedVAE/GSE90063/panel1/Stat3-full.svg"><img src="plots/PerturbedVAE/GSE90063/panel1/Stat3-full.svg" width="405" alt="训练损失 · 验证分数"></a> |
| **PerturBench LatentAdditive**<br>全测 · 176 个测试细胞 | <a href="prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg"><img src="prediction-plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg" width="405" alt="Stat3 全测 实测与预测"></a> | <a href="plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg"><img src="plots/LatentAdditive/GSE90063/panel1/Stat3-full.svg" width="405" alt="拟合目标 · 验证分数"></a> |
