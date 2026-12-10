# 模型训练和复现入口

各方法如何将真实组合接到模型输入、如何预测单靶，参见[31 种适配说明](ADAPTATIONS.md)。发布的训练源按原有 11 法和后续两轮目录保存。本页的运行示例从仓库根目录执行，先完成[数据与划分](../protocol/README.md)中的输入准备。

## 核对结果和训练一个目标

计分重放可在没有原始矩阵或 GPU 时执行，入口及数据见[结果索引](../results/README.md)。训练须重建 GEO 表达；生成模型也需要作者固定提交，部分方法还需 CUDA 或独立下载的公开权重。当前环境核验了冻结数据和发布分数，31 种模型未在一个新电脑和干净虚拟环境里全部重新长训。

以下是第一组 GSE211862 的 Myod1，用作者 Set Transformer 的集合层拟合一个目标。两种预算用不同的留出细胞。

```sh
python -m pip install -r training/requirements.txt
python training/fetch_sources.py --methods SetTransformer --to upstream
python training/run.py --panel work/panel1 --case GSE211862_Myod1 --method SetTransformer --budget zero --upstream upstream --out runs --check
python training/run.py --panel work/panel1 --case GSE211862_Myod1 --method SetTransformer --budget zero --upstream upstream --out runs
python training/experiments/full/native_completion/sets_priors/run_sets_priors.py SetTransformer --fold panel1__GSE211862_Myod1
```

零测入口的 --check 先验证可见性、读取输入并加载适配器。全测入口从本折训练和验证矩阵读取目标单靶，验证选择最佳检查点。运行后请检查其设备、早停原因和历史曲线。两套数据各四组，可把上面目标换成[冻结清单](../protocol/full/fold_audit.json)中的任一折。

## 31 种方法入口索引

把表中路径前的本地目录分别理解成 training/experiments/zero_round_1、training/experiments/zero_round_2 或 training/experiments/full。后两轮代码默认搜索对应分支通过 prepare.py 得到的折数据。显式单折选项依照脚本的 --help。部分脚本沿用逐折安全上限或续训入口，具体最终停止状态见[训练记录](../learning-curves/README.md)。

| 方法 | 零测 | 全测 |
| --- | --- | --- |
| SAMS-VAE、CRADLE-VAE、PerturbedVAE、CellCap、scDisInFact | training/run.py --method METHOD --budget zero | full/native_completion/generative/worker.py METHOD FOLD |
| scLAMBDA、Scouter、Set Transformer、Janossy Pooling、NAM | training/run.py --method METHOD --budget zero | full/native_completion/sets_priors/run_sets_priors.py METHOD --fold FOLD |
| PerturBench LatentAdditive | training/run.py --method LatentAdditive --budget zero | full/table_jobs/run_latent.py --fold FOLD |
| EpiK、EpistasisEB | zero_round_1/kernels/fit_kernels.py METHOD | full/kernels/fit_kernels.py METHOD |
| BITS、xRFM | zero_round_1/kernels/fit_bits.py 或 fit_xrfm.py | full/kernels/fit_bits.py 或 fit_xrfm.py |
| KAN、Mamba-2、ModernNCA、TabM | zero_round_1/neural/run.py METHOD | full/neural/run.py METHOD |
| TabPFNv2、MapPFN | zero_round_1/pfn/tab_adapter.py 或 map_adapter.py | full/pfn/tab_adapter.py 或 map_adapter.py |
| Polynormer、CHAT-GNN、TaylorNet | zero_round_2/graph/train_graph.py METHOD | full/graph/train_graph.py METHOD |
| ReMasker、PMAE、TabINR | zero_round_2/impute/run_imputers.py METHOD | full/impute/run_imputers.py METHOD |
| TabR、RealMLP、GRANDE | zero_round_2/tabular/run.py METHOD | full/table_jobs/run_tabular.py METHOD |
| xLSTM-mLSTM | zero_round_2/xlstm/run.py | full/xlstm/run.py |

生成模型的全测先用 pinned upstream 获取所需代码。stage.py 校验提交与折输入，将零测适配有针对性地转接到全测。它会检查同组捕获批次、基因顺序及所有划分的细胞计数。

```sh
python -m pip install -r training/requirements-vae.txt
python training/fetch_sources.py --methods SAMS-VAE CRADLE-VAE PerturbedVAE CellCap scDisInFact --to upstream
python training/experiments/full/native_completion/generative/stage.py
python training/experiments/full/native_completion/generative/worker.py SAMS-VAE panel1__GSE211862_Myod1
python training/experiments/full/native_completion/generative/cpu_scdis/worker_cpu.py scDisInFact panel1__GSE90063_Stat3
```

原始训练脚本含 Windows 文件锁的入口应在 Windows 使用。旧论文模型访问上游时按[固定提交](upstreams.json)获取，上游依赖另行安装。scLAMBDA 和 Scouter 的 GenePT 可用[原作者公开文件](https://drive.google.com/drive/folders/1koperOkF4SfGt9aJgJ1yiQnmDY6zKvLV)及 prepare_genept.py 重建，默认全测路径 work/genept_targets.npz。若使用其他目录，通过 TRIPLET_SOURCES、TRIPLET_GENEPT 或 TRIPLET_PREPARED 指定。
   
## 外部模型与依赖

本机使用 Python 3.9、PyTorch 2.8.0 和 CUDA 12.8 上运行大部分分支。新版表格/核式依赖建议单独建环境，按脚本需要安装 scipy、numba、einops、rtdl-num-embeddings、xrfm 0.4.5、tabpfn 2.2.1。项目提供含 companion LICENSE 的必要作者模块，原仓库仍是许可证及后续版本入口。[第三方来源](THIRD_PARTY.md)

冻结权重位置及 SHA-256 见[预训练模型适配](experiments/zero_round_1/pfn/README.md)。请从作者发布处取得 mappfn-base.ckpt 及 tabpfn-v2-regressor.ckpt，并放在 training/experiments/zero_round_1/pfn。两法本地建立训练上下文，没有本地学习损失曲线。数值表使用作者原版本权重，而拟合模型的最佳检查点由各训练入口产生。
