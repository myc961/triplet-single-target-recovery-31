# 按训练条件重算简单基线

| 基线 | 同批次内怎样估计 A |
| --- | --- |
| 零效应 | 所有基因的预测效应均为 0。常数预测的 Pearson 无定义。 |
| 训练条件平均效应 | 各可见扰动条件分别减去同批训练对照，再按条件等权平均。 |
| 双靶减搭档 | A+B 与 B 的差、A+C 与 C 的差，两条路径等权平均。 |
| 三靶减搭档双靶 | A+B+C 与 B+C 的差。 |
| 三靶校正 | 两条双靶差分之和，减去 A+B+C 与 B+C 的差。 |
| 可见单靶训练均值 | 全测条件下，A 的训练均值减同批训练对照。 |

先按批次计算每基因效应，再按各批次目标单靶测试细胞数加权。比较实测值时使用同一训练对照。详细定义见[指标与公式](../results/formulas.md)。

```sh
python baselines/run.py --prepared work --panel 1 --case GSE90063_Stat3 --out baseline-runs --check-published
python baselines/full.py --full training/experiments/full --out baseline-runs/full
```

代码使用[准备步骤](../protocol/README.md)生成的输入。全测输出包含 24 折、每折六种基线和真值的效应向量。零测脚本使用冻结划分，输出五种基线的逐基因预测、实测效应和四项分数。参数 `--check-published` 将这些向量及分数与本仓库的零测结果逐项核对。[结果导航](../results/README.md)
