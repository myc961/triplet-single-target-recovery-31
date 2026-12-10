# 结果核验

## 发布结果

运行 `python results/verify_scores.py` 可从公开的 48 个实测平均效应向量，以及 1,752 个预测向量复算全部四项指标。逐靶 1,752 行包含 1,488 条模型评分与 264 条基线评分，汇总 146 行。31 种方法在每个数据集和协议下各有 12 个测试靶次。

零测的原有 11 种方法保留上个项目的分数。新增 20 种使用相同冻结零测折。全测沿用 70∶15∶15 冻结划分。补跑的十种方法新增 240 个全测折，均有验证选点记录。这 240 折中，216 折按各自的验证停滞条件停止，PerturbedVAE 的 24 折达到 150 轮上限并使用保留的验证检查点。PerturbedVAE 的旧零测 24 折也达到 150 轮上限。

[汇总分数](results/scores-summary.csv) · [逐靶分数](results/scores-per-target.csv) · [模型与基线计算公式](results/formulas.md) · [原论文任务核对](results/original-reproduction.md)

## 本机记录复核

- 逐项比对了本机预测和实测效应存档，复算 1,752 条逐靶评分、584 条三靶组均值、146 条汇总以及首页 124 个模型分数。GSE90063 第 1 组 Stat3 的固定测试集分别为零测 355 个和全测 176 个细胞。见[逐靶结果表](results/scores-per-target.csv)和[结果图](learning-curves/stat3.md)。
- 复查 1,488 条运行索引，核对 199,558 条曲线记录的本机来源、数值和选点。1,392 张曲线可由存档重画。旧零测 264 折已补入有回执支持的停止原因和回执哈希。MapPFN 和 TabPFNv2 共 96 条为冻结权重推断，曲线栏为空。见[运行索引](learning-curves/runs.csv)和[曲线数据](learning-curves/history.csv.gz)。
- 每幅逐靶图发布前从该折向量复算四项分数，对应同一方法、数据集、三靶组、目标和预算的曲线。可运行下面的命令复算两类结果。

~~~bash
python results/verify_scores.py
python learning-curves/plot_predictions.py
~~~

## 从公开数据开始

[数据准备](protocol/README.md)说明原始文件、细胞条码和 2,000 个评估基因的来源。仓库公开组级平均效应、划分清单、训练适配和可发布的训练记录。原始表达矩阵由 GEO 提供，训练源码及适用的许可证见各方法上游。

[训练入口与依赖](training/README.md) · [训练和验证曲线](learning-curves/README.md)


离线核验通过 24 个零测折的冻结索引，并用本机 GEO 预处理输入重建了 24 个全测训练输入。全测的 144 条基线向量逐项重算，最大绝对差为 0。另从头拟合了第一组 GSE211862 的 NAM Myod1 全测折，2,000 个预测效应与存档一致。
