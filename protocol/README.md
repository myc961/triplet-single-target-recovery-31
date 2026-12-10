# 从 GEO 计数重建三靶轮换数据

一次实验只选一个三靶组合。保留该组的对照、三个单靶、三个双靶及三靶细胞。每次拟合把组内一个靶点设为单靶恢复目标，另外两靶可以提供搭档证据。两个数据集分别计算。组间有相同靶点和部分相同细胞。

| 组别 | GSE90063（该组细胞数） | GSE211862（该组细胞数） |
|---|---|---|
| 1 | Nfkb1、Stat1、Stat3（7,543） | Ascl1、Myod1、Pou5f1（4,478） |
| 2 | Nfkb1、Rel、Stat1（7,528） | Ascl1、Hnf1a、Pou5f1（4,314） |
| 3 | Nfkb1、Spi1、Stat1（7,031） | Hnf1a、Myod1、Pou5f1（4,224） |
| 4 | Maff、Nfkb1、Stat1（6,742） | Ascl1、Hnf1a、Myod1（3,911） |

GSE90063 使用 GSM2396857 未刺激的小鼠骨髓来源树突细胞。用作者的 guide–barcode 表匹配表达矩阵，只把确实检测到非靶向 guide 且没有靶向 guide 的细胞编码为对照。GSE211862 使用重复 1 的小鼠胚胎成纤维细胞，限 48 小时。按作者的 `inferred_category_real` 识别过表达的转录因子，保留报告载体但不含目标因子的细胞作对照，并排除未转染细胞；Oct4 使用基因名 Pou5f1。[GSE90063 原始样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM2396857) · [GSE211862 原始研究](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211862)

GSE90063 第一组沿用已有实验的三靶组合。GSE211862 第一组优先选七类非对照条件中最小细胞数最高的组合。后续三个组都排除第一组，再按同一覆盖标准排序；并列时依次取细胞数变异系数较低、总数较大和字母顺序靠前的组合。选择只使用实测条件标签和数量。每个组合的七类非对照和对照数量都列在 [manifest.json](manifest.json) 的 `condition_counts` 字段中。

## 零测与全测

| 预算 | 训练与验证 | 最终测试 |
| --- | --- | --- |
| 零测 | 目标单靶全部隐藏。其他扰动条件和对照沿用旧仓库冻结的训练和验证行。 | 旧项目固定留出的目标单靶行。例：第一组 Stat3 测试 355 个。 |
| 全测 | 对照及七类扰动分别按 70∶15∶15 划分。目标单靶训练行可用于拟合或构造推断上下文。需要验证选点的方法可读取该条件的验证行。按捕获批次分配整数配额。 | 每个目标使用所在条件的最后约 15%。例：第一组 Stat3 测试 176 个。 |

全测从零测看过的非目标训练行和验证行起步，在其余细胞中按固定 hash 顺序补全各条件的配额。一个数据集内，同一细胞在不同三靶组始终属于同一划分。对两个预算的绝对分数差值，应考虑目标测试细胞也有变化。

| 数据记录 | 入口 |
| --- | --- |
| 各组三靶的恢复方向与细胞数 | [在线查询](directions/README.md) |
| 零测与旧少测冻结索引 | [原始索引](frozen/) |
| 全测逐细胞划分和训练输入哈希 | [逐折分割表](full/assignments/) · [折清单](full/fold_audit.json) |
| 全测按条件 × 批次分配的细胞数 | [拆分计数 CSV](full/split_counts.csv) · [每组汇总 CSV](full/panel_split_summary.csv) |
| 全测一致性审计 | [核验脚本](verify_full.py) · [审计记录](full/split_verification.json) |

旧索引文件里还有原来少测所用的字段，用来完整保留冻结文件的哈希和读入兼容。新项目结果表使用零测与全测两种预算。

## 检查划分与重建真实输入

这些命令从仓库根目录执行。数值重算需要 NumPy、pandas 等包。原始表达从 GEO 按需获取，24 折全测重建需要两套数据及 4 个组。

```sh
python -m pip install -r protocol/requirements.txt
python protocol/prepare.py --verify
python protocol/verify_full.py
python protocol/fetch.py --dataset GSE90063 --out work/geo
python protocol/fetch.py --dataset GSE211862 --out work/geo
python protocol/prepare.py --raw work/geo --out work --panel 1
python protocol/prepare.py --raw work/geo --out work --panel 2
python protocol/prepare.py --raw work/geo --out work --panel 3
python protocol/prepare.py --raw work/geo --out work --panel 4
python training/experiments/zero_round_1/prepare.py
python training/experiments/full/prepare.py
python protocol/verify_full.py --rebuilt training/experiments/full
```

默认把 GEO 准备结果放在仓库下的 work。可以用环境变量 TRIPLET_PREPARED 指定另一个绝对路径。全测与零测汇总输入默认写在对应 experiments 分支，备份或验证时可用 TRIPLET_EXPERIMENT_ROOT 指到单独的输出目录。

全测 data 目录中每折的 cells.npz 只包括训练和验证表达矩阵。heldout 下另存每个捕获批次的目标实测均值效应。测试真值始终以同批训练对照为参照。表达尺度、评估基因及四项分数的定义见[结果导航](../results/README.md)。开始拟合见[训练入口](../training/README.md)。
