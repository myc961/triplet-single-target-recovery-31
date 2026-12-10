# 八组三靶组合的逐靶结果

[四组汇总结果](../README.md) · [论文与方法](../../README.md)

零测沿用 GitHub 冻结划分，目标单靶细胞全部退出训练和验证。全测将对照和各扰动条件分别按 70%／15%／15% 划分，使用目标单靶的训练细胞。两套协议的单靶测试细胞不同，测试样本变化也会影响两套成绩之间的分差。

ATE 评价全部 2,000 个基因，Top20 评价当折实测绝对效应最大的 20 个基因。先单独评分每个靶点，组内等权平均三个靶点，再等权平均四组。表中显示四位小数，CSV 保留原始精度。「—」表示指标无定义。恒为零的效应预测没有 Pearson 相关。

| 数据集 | 组合编号 | 三个目标靶点 | 零测 | 全测 |
| --- | --- | --- | --- | --- |
| GSE90063 | 1 | Nfkb1、Stat1、Stat3 | [零测](GSE90063-panel1-zero.md) | [全测](GSE90063-panel1-full.md) |
| GSE90063 | 2 | Nfkb1、Rel、Stat1 | [零测](GSE90063-panel2-zero.md) | [全测](GSE90063-panel2-full.md) |
| GSE90063 | 3 | Nfkb1、Spi1、Stat1 | [零测](GSE90063-panel3-zero.md) | [全测](GSE90063-panel3-full.md) |
| GSE90063 | 4 | Maff、Nfkb1、Stat1 | [零测](GSE90063-panel4-zero.md) | [全测](GSE90063-panel4-full.md) |
| GSE211862 | 1 | Ascl1、Myod1、Pou5f1 | [零测](GSE211862-panel1-zero.md) | [全测](GSE211862-panel1-full.md) |
| GSE211862 | 2 | Ascl1、Hnf1a、Pou5f1 | [零测](GSE211862-panel2-zero.md) | [全测](GSE211862-panel2-full.md) |
| GSE211862 | 3 | Hnf1a、Myod1、Pou5f1 | [零测](GSE211862-panel3-zero.md) | [全测](GSE211862-panel3-full.md) |
| GSE211862 | 4 | Ascl1、Hnf1a、Myod1 | [零测](GSE211862-panel4-zero.md) | [全测](GSE211862-panel4-full.md) |

16 张分表共收录 1,488 条模型评分和 264 条简单基线评分。[逐靶 CSV](../scores-per-target.csv) · [各组三靶均值 CSV](../scores-per-triplet.csv)
