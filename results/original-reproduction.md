# 十种补跑方法的原论文任务核对

[31 种方法的论文、模型与实验成绩](../README.md) · [两套数据的全测和零测](README.md)

十种方法均有原论文相关任务的本机执行和评分记录。数据划分、汇总方式和指标定义的差异见各行说明。这些记录评价原论文任务。两套小鼠数据的零测和全测成绩另见结果表。

| 方法 | 原论文任务 | 论文或作者发布指标 | 本机原任务指标 | 核对结论 |
| --- | --- | --- | --- | --- |
| [SAMS-VAE](https://papers.neurips.cc/paper_files/paper/2023/hash/0001ca33ba34ce0351e4612b744b3936-Abstract-Conference.html) | Norman 未见组合，作者划分 0、种子 0 | 测试 ATE-Pearson 0.7073，ATE-R² 0.4820 | 测试 ATE-Pearson 0.6933，ATE-R² 0.4658 | 同作者配置完成 30,000 步，分数接近。原生指标已保存，随后的附加基线统计遇到内存限制。 |
| [CRADLE-VAE](https://ojs.aaai.org/index.php/AAAI/article/view/33695) | Norman 3σ 未见组合，划分 0 | 五划分 ATE-Pearson 0.7119±0.03，ATE-R² 0.5040±0.04 | 单划分 ATE-Pearson 0.6772，ATE-R² 0.4522 | 单划分完成。验证损失第 42 轮最佳，第 92 轮早停。原文另报 QCPR，本机未测。 |
| [PerturbedVAE](https://proceedings.mlr.press/v306/jiang26ad.html) | Norman 用单靶预测未见双靶 | 表 14 条件级 Δ-Pearson 0.6869±0.0005，R² 0.9965±0.0005。表 2 细胞级 R² 0.9865±0.0009 | 效应 Pearson 0.7788±0.0133，标准表达均值 R² 0.9868±0.0006 | 五个种子均完成。细胞、双靶条件与评估定义有差异，分数仅并列记录。 |
| [CellCap](https://pubmed.ncbi.nlm.nih.gov/40187352/) | 图 2 模拟场景 3，共享程序随伪时间的变化 | P1 Pearson −0.842，P2 Pearson −0.846 | P1 Pearson −0.8701，P2 Pearson −0.8493 | 使用作者脚本重新生成模拟数据，第 938 轮早停。两个方向与原文一致，数值接近。 |
| [scDisInFact](https://www.nature.com/articles/s41467-024-45227-w) | 模拟数据共享潜变量的批次混合 | 图 2d 九个模拟的平均 ASW 0.9578 | 作者开放示例矩阵的 ASW 0.9562 | 完成一个示例，指标与原文模拟范围一致。训练目标有下降记录，未设独立验证损失。 |
| [scLAMBDA](https://pmc.ncbi.nlm.nih.gov/articles/PMC11643044/) | Adamson 未见单靶，划分 0 | 十划分平均 PCC 0.786 | 单划分 22 个留出靶点平均 PCC 0.8192 | 完成 200 轮。本机由 GEARS 版本矩阵筛选 5,000 个高变基因，比较范围为一个划分。 |
| [Scouter](https://www.nature.com/articles/s43588-025-00912-8) | Adamson 作者第 1 划分的 17 个测试靶点 | 同划分中位数，标准化 MSE 0.1175，1−PCC 0.0425 | 同口径中位数，标准化 MSE 0.1297，1−PCC 0.0452 | 完成 19 轮，测试靶点与作者划分一致。两项误差略高于作者。 |
| [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) | 合成集合最大值回归，SAB 加 PMA | MAE 0.2085±0.0127 | 单种子测试 MAE 0.4575 | 完成 20,000 次更新。实测误差高于原文，末段验证误差仍波动。 |
| [Janossy Pooling](https://openreview.net/forum?id=BJluy2RcFm) | 十个整数的方差回归，二元 MLP | RMSE 3.49±0.48，MAE 1.733±0.146 | 单种子 RMSE 4.7321，MAE 2.4282 | 完成作者设定的 1,000 轮。两项误差均高于原文，论文数字是多次运行汇总。 |
| [NAM](https://papers.neurips.cc/paper_files/paper/2021/hash/251bd0442dfcc53b5a761e050f8022b8-Abstract.html) | California Housing 回归，作者数据划分 | 五折多成员集成 RMSE 0.562±0.007 | 三个折的首成员平均 RMSE 0.5896 | 已评估单模型。作者每折集成 20 个训练／验证切分的模型，两种汇总口径不同。 |
