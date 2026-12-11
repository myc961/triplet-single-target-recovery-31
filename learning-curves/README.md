# 31 种方法的预测结果与训练曲线

[四套结果拼图](../README.md#四套结果拼图) · [GSE90063 图集](by-dataset/GSE90063/README.md) · [GSE211862 图集](by-dataset/GSE211862/README.md) · [查看 Stat3 四方法实测与预测图，以及各自的训练曲线](stat3.md) · [查看四项指标与全部逐靶分数](../results/README.md)

选择方法后，展开对应三靶组。同一行并排展示同一靶点、同一协议的结果图和拟合曲线。每种方法有 48 张结果图，图中分数由本机实验保存的实测和预测效应复算。29 种方法有 1,392 张本地训练或统计拟合曲线。MapPFN 和 TabPFNv2 使用冻结权重推断，两者的曲线栏留空。

| 方法 | 曲线或拟合证据 |
|---|---|
| [SAMS-VAE](methods/SAMS-VAE.md) | 48 张训练和验证曲线 |
| [CRADLE-VAE](methods/CRADLE-VAE.md) | 48 张训练和验证曲线 |
| [PerturbedVAE](methods/PerturbedVAE.md) | 48 张训练和验证曲线 |
| [CellCap](methods/CellCap.md) | 48 张训练和验证曲线 |
| [scDisInFact](methods/scDisInFact.md) | 48 张训练和验证曲线 |
| [PerturBench LatentAdditive](methods/LatentAdditive.md) | 48 张训练和验证曲线 |
| [scLAMBDA](methods/scLAMBDA.md) | 48 张训练和验证曲线 |
| [Scouter](methods/Scouter.md) | 48 张训练和验证曲线 |
| [Set Transformer](methods/SetTransformer.md) | 48 张训练和验证曲线 |
| [Janossy Pooling](methods/JanossyPooling.md) | 48 张训练和验证曲线 |
| [NAM](methods/NAM.md) | 48 张训练和验证曲线 |
| [KAN](methods/KAN.md) | 48 张训练和验证曲线 |
| [Mamba-2](methods/Mamba-2.md) | 48 张训练和验证曲线 |
| [ModernNCA](methods/ModernNCA.md) | 48 张训练和验证曲线 |
| [TabM](methods/TabM.md) | 48 张训练和验证曲线 |
| [BITS](methods/BITS.md) | 48 张统计拟合图 |
| [EpiK](methods/EpiK.md) | 48 张统计拟合图 |
| [EpistasisEB](methods/EpistasisEB.md) | 48 张统计拟合图 |
| [xRFM](methods/xRFM.md) | 48 张统计拟合图 |
| [MapPFN](methods/MapPFN.md) | 冻结权重推断说明 |
| [TabPFNv2](methods/TabPFNv2.md) | 冻结权重推断说明 |
| [Polynormer](methods/Polynormer.md) | 48 张训练和验证曲线 |
| [CHAT-GNN](methods/CHAT-GNN.md) | 48 张训练和验证曲线 |
| [TaylorNet](methods/TaylorNet.md) | 48 张训练和验证曲线 |
| [ReMasker](methods/ReMasker.md) | 48 张训练和验证曲线 |
| [PMAE](methods/PMAE.md) | 48 张训练和验证曲线 |
| [TabINR](methods/TabINR.md) | 48 张训练和验证曲线 |
| [TabR](methods/TabR.md) | 48 张训练和验证曲线 |
| [RealMLP](methods/RealMLP.md) | 48 张训练和验证曲线 |
| [GRANDE](methods/GRANDE.md) | 48 张训练和验证曲线 |
| [xLSTM-mLSTM](methods/xLSTM-mLSTM.md) | 48 张训练和验证曲线 |

## 数据和复画

- [每折运行索引、选点和来源日志哈希](runs.csv)
- [逐步曲线数据 CSV（gzip）](history.csv.gz)
- [拟合曲线绘图脚本](plot.py)
- [结果图与配对页生成脚本](plot_predictions.py)

横轴可能是 epoch、优化步或统计拟合迭代。EpiK 和 EpistasisEB 保存优化目标，验证评分在优化结束后汇总。BITS 展示选定惩罚参数的提升路径，最终预测还经过 relaxed lasso 重拟合。xRFM 的最终局部评估保留在数据表中。局部轨迹超过 12 条时，浅色线显示各次拟合，粗线显示同一迭代有观测记录的中位数。不同方法的目标函数和纵轴单位不同。

```bash
python learning-curves/plot.py --method SAMS-VAE --dataset GSE211862 --panel 1 --target Myod1 --budget full
python learning-curves/plot.py
```

上述两条命令仅使用 Python 标准库。运行第二条命令会重画所有有本地迭代记录的折。下列命令使用 NumPy 和 Matplotlib，重画前逐图复算并核对四项评分。

```bash
python -m pip install numpy matplotlib
python learning-curves/plot_predictions.py
```
