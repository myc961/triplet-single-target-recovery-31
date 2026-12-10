# 第三方实现与来源

原有模型代码通过 [固定上游提交清单](upstreams.json) 按需检出。目录内的代码保留作者版权及相应许可证。本仓库中的比较结果和适配代码按方法分别使用。

| 部分 | 上游出处 | 本地许可证 |
| --- | --- | --- |
| efficient-kan | [efficient-kan](https://github.com/Blealtan/efficient-kan) | 相邻 KAN-LICENSE |
| Mamba-2 最小实现 | [mamba2-minimal](https://github.com/tommyip/mamba2-minimal) | 相邻 Mamba2-minimal-LICENSE |
| ModernNCA | [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 相邻 ModernNCA-LICENSE |
| TabM | [TabM](https://github.com/yandex-research/tabm) | 相邻 TabM-LICENSE |
| TabR、RealMLP、GRANDE | [TabR](https://github.com/yandex-research/tabular-dl-tabr)、[RealMLP](https://github.com/dholzmueller/pytabkit)、[GRANDE](https://github.com/s-marton/GRANDE) | 相邻 LICENSE_tabr、LICENSE_realmlp、LICENSE_grande |
| xLSTM mLSTM | [xLSTM](https://github.com/NX-AI/xlstm) | 相邻 LICENSE.upstream |
| xRFM | [xRFM](https://github.com/dmbeaglehole/xrfm) | 从公开包取得 |
| TabPFN v2、MapPFN | [Prior Labs](https://github.com/PriorLabs/TabPFN)、[MapPFN](https://github.com/marvinsxtr/MapPFN) | 公开权重由作者发布，使用时遵循原许可证 |

数据取自公开 GEO 记录 GSE90063 与 GSE211862。冻结文件包含复查所需的公开样本索引、标签、批次和基因列。原始测序数据、作者模型权重和本机训练检查点应从各自来源重建。
