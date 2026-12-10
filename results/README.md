# 31 种方法的实验结果

[首页排名总表](../README.md) · [原论文任务核对](original-reproduction.md) · [按数据集汇总](dataset-summary.md) · [八组三靶的逐靶评分](triplets/README.md) · [逐靶结果图和训练曲线](../learning-curves/README.md)

零测沿用 GitHub 冻结划分，目标单靶细胞全部退出训练和验证。全测将对照和各扰动条件分别按 70%／15%／15% 划分，使用目标单靶的训练细胞。两套协议的单靶测试细胞不同，测试样本变化也会影响两套成绩之间的分差。

## 四项指标与原始精度

ATE 评价全部 2,000 个基因，Top20 评价当折实测绝对效应最大的 20 个基因。先单独评分每个靶点，组内等权平均三个靶点，再等权平均四组。表中显示四位小数，CSV 保留原始精度。「—」表示指标无定义。恒为零的效应预测没有 Pearson 相关。

[四组汇总 CSV](scores-summary.csv) · [逐靶 CSV](scores-per-target.csv) · [逐组均值 CSV](scores-per-triplet.csv) · [指标与基线公式](formulas.md) · [完整 Word 报告](31-method-report.docx)

分数覆盖 31 种方法、24 个预测目标和两套协议，合计 1,488 条逐靶模型评分。另有 264 条简单基线评分。
