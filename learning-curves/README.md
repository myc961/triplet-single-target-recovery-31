# 31 种方法的训练和验证曲线

选择方法后，可以按数据集、三靶组和目标打开零测或全测曲线。每种方法有 48 个运行记录。29 种方法的 1,392 张曲线包含真实记录的本地训练或统计拟合轨迹。MapPFN 和 TabPFNv2 均属冻结推断。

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
- [绘图脚本](plot.py)

横轴可能是 epoch、优化步或统计拟合迭代。EpiK 和 EpistasisEB 保存优化目标，验证评分在优化结束后汇总。BITS 展示选定惩罚参数的提升路径，最终预测还经过 relaxed lasso 重拟合。xRFM 的最终局部评估保留在数据表中。局部轨迹超过 12 条时，浅色线显示各次拟合，粗线显示同一迭代有观测记录的中位数。不同方法的目标函数和纵轴单位不同。

```bash
python learning-curves/plot.py --method SAMS-VAE --dataset GSE211862 --panel 1 --target Myod1 --budget full
python learning-curves/plot.py
```

脚本只使用 Python 标准库。运行第二条命令会重画所有有本地迭代记录的折。
