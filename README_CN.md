# Hyp-OCDiGCN-c

Hyp-OCDiGCN-c 是一个基于 Logs2Graph/OCDiGCN 思路重写的日志图异常检测实验项目。项目保留日志图构造和 DiGCN 编码器主干，将原始 SVDD 检测头扩展为三类检测方式：

- 欧氏空间 SVDD；
- 固定曲率庞加莱球 SVDD；
- 可学习曲率庞加莱球 SVDD。

项目默认以 HDFS 为主实验数据集，同时提供 Hadoop、Thunderbird、HDFSv3 TraceBench 的主实验入口，以及 HDFS/HDFSv3 的机制验证实验。所有生成图、缓存、表格和图片均写入指定输出目录，不修改 `Logs2Graph-main` 原始源码。

## 项目结构

```text
Hyp-OCDiGCN-c/
  scripts/
    run_hdfs_all.py                         # HDFS 主实验 + 全消融
    run_hdfs_ablation_only.py               # HDFS 只跑消融实验
    run_hadoop_main.py                      # Hadoop 主实验
    run_thunderbird_main.py                 # Thunderbird 主实验
    run_hdfsv3_main.py                      # HDFSv3 TraceBench 主实验
    run_hdfs_hdfsv3_mechanism_experiments.py# 结构与距离机制实验
    calc_hdfs_hdfsv3_graph_norms.py         # 训练后嵌入范数统计
  src/hyp_ocdigcn/
    data_hdfs.py
    data_hadoop.py
    data_thunderbird.py
    data_hdfsv3.py
    models.py
    hyperbolic.py
    trainer.py
    experiments.py
    plots.py
    metrics.py
```

## 环境

建议使用已有的 `log2g` conda 环境。依赖版本与 `Logs2Graph-main/requirements.txt` 保持一致：

```powershell
pip install -r .\Hyp-OCDiGCN-c\requirements.txt
```

主要依赖包括：

```text
torch
pandas
scikit-learn
matplotlib
networkx
numpy
scipy
```

## 数据路径

默认 HDFS/Hadoop/Thunderbird 数据来源：

```text
Logs2Graph-main/Data
```

HDFS 需要：

```text
Logs2Graph-main/Data/HDFS/HDFS.log_structured.csv
Logs2Graph-main/Data/HDFS/anomaly_label.csv
Logs2Graph-main/Data/Gloves/Results/EmbeddingDict_HDFS.json
```

Hadoop 和 Thunderbird 使用 Logs2Graph 已构造的 Raw 图文件。

HDFSv3 TraceBench 需要单独传入数据目录，例如：

```text
Logs2Graph-main/Data/HDFS_v3_TraceBench
```

或：

```text
D:\data\Downloads\HDFS_v3_TraceBench
```

## HDFS 主实验与全消融

正式运行：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_all.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hdfs_full `
  --epochs 150 `
  --batch-size 64 `
  --ablation full `
  --device cuda
```

默认参数：

```text
--num-graphs 100000
--anomaly-ratio 0.03
--hidden-dim 128
--layers 2
--encoder-lr 1e-3
--curvature-lr 1e-4
--c-min 0.05
--c-max 5.0
--curvature-gamma 1e-4
```

数据划分方式：

- 正常图按 `70/15/15` 划分为 train/val/test；
- 异常图默认不进入训练集，按 `50/50` 划分到 val/test；
- 训练污染率消融会按指定污染率向训练集注入异常样本。

主实验包括：

```text
main_euclidean
main_poincare_fixed_c1
main_poincare_learnable_c1
```

全消融包括：

```text
cinit_fixed_*       # 固定曲率 c 下的曲率敏感性
cinit_learnable_*   # 可学习曲率初始化敏感性
dim_*               # embedding dimension 消融，基础模型为固定曲率双曲 SVDD
contam_*            # 训练污染率消融，基础模型为固定曲率双曲 SVDD
```

## 只运行消融实验

如果主实验已经完成，只想重新跑消融：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_ablation_only.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hdfs_ablation_only `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

该入口只运行 19 个消融实验：

```text
c_init:        10 个，固定曲率 vs 可学习曲率
hidden_dim:     4 个，固定曲率双曲 SVDD
contamination:  5 个，固定曲率双曲 SVDD
```

## 冒烟测试

用于确认代码、依赖、数据路径和输出流程可用：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_all.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\smoke `
  --num-graphs 200 `
  --anomaly-ratio 0.03 `
  --epochs 2 `
  --batch-size 32 `
  --ablation quick `
  --device cpu
```

冒烟测试只用于验证运行流程，不用于论文结果。

## 补充数据集主实验

Hadoop：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hadoop_main.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hadoop_main `
  --num-graphs all `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

Thunderbird：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_thunderbird_main.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\thunderbird_main `
  --num-graphs all `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

HDFSv3 TraceBench：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfsv3_main.py `
  --source-data .\Logs2Graph-main\Data\HDFS_v3_TraceBench `
  --output-dir .\results\hdfsv3_main `
  --num-graphs 10000 `
  --anomaly-ratio 0.10 `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

HDFS 图和 HDFSv3 图的语义不同：HDFS 图是 block-level 日志模板转移图；HDFSv3 图是 task-level trace dependency graph。HDFSv3 更适合作为补充结构化系统行为图实验，而不是 HDFS v1 的完全同构复现。

## 机制验证实验

机制实验用于分析双曲 SVDD 的适配性，而不是替代主性能实验。包含两部分：

- 实验1：计算日志图结构指标 `eta`、`delta`、`delta_over_diameter`；
- 实验2：训练后比较正常/异常样本到正常簇中心的距离差值、比值和标准化分离度。

运行命令：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_hdfsv3_mechanism_experiments.py `
  --hdfs-source-data .\Logs2Graph-main\Data `
  --hdfsv3-source-data .\Logs2Graph-main\Data\HDFS_v3_TraceBench `
  --output-dir .\results\hdfs_hdfsv3_mechanism `
  --hdfs-num-graphs 100000 `
  --hdfs-anomaly-ratio 0.03 `
  --hdfsv3-num-graphs 100000 `
  --hdfsv3-anomaly-ratio 0.03 `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

输出表：

```text
tables/experiment1_graph_structure_summary.csv
tables/experiment1_graph_structure_details.csv
tables/experiment2_center_distance_summary.csv
tables/experiment2_center_distance_details.csv
```

## 训练后嵌入范数统计

用于统计训练后图级嵌入的二范数：

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\calc_hdfs_hdfsv3_graph_norms.py `
  --output-csv .\results\hdfs_hdfsv3_embedding_norms.csv `
  --hdfs-num-graphs 5000 `
  --hdfs-anomaly-ratio 0.03 `
  --hdfsv3-num-graphs 5000 `
  --hdfsv3-anomaly-ratio 0.03 `
  --epochs 30 `
  --batch-size 64 `
  --device cuda
```

该实验统计的是训练后编码器输出的图级嵌入范数；对双曲检测头，还会统计指数映射后的庞加莱球内嵌入范数。

## 输出文件

每个实验的输出目录通常包含：

```text
cache/                         # 图缓存
tables/runs.csv                # 每个 run 的最终指标
tables/epochs.csv              # 每个 epoch 的 loss 和 val/test 指标
tables/ablation_summary.csv    # 消融汇总
tables/scores_<run_id>_val.csv # 验证集逐图分数
tables/scores_<run_id>_test.csv# 测试集逐图分数
figures/*.svg                  # 论文图
figures/*.png                  # 同名 PNG
figures/*.csv                  # 每张图使用的原始作图数据
```

主要图包括：

```text
roc_main.svg
pr_main.svg
main_auc_ap.svg
train_loss_*.svg
val_ap_*.svg
val_roc_auc_*.svg
curvature.svg
ablation_c_init.svg
ablation_hidden_dim.svg
ablation_contamination.svg
```

只做消融实验时，不生成主实验 ROC/PR 图，只生成消融相关图。

## 结果解释注意事项

- 主实验以 validation AP 选择最佳 epoch，测试集只用于最终评估。
- 双曲 SVDD 的异常分数是样本到训练正常中心的庞加莱距离，不是样本到原点的距离。
- 可学习曲率通过 sigmoid 映射限制在 `[c_min, c_max]`，并可使用轻量曲率正则项稳定训练。
- HDFSv3 图由 trace 父子依赖关系构造，常表现为树或森林结构；这与 HDFS 的 block-level 日志模板转移图不同。
- `num-graphs all` 会显著增加图生成与训练时间，建议先用小规模 smoke test 确认环境。

## 单元测试

```powershell
D:\programs\miniconda3\envs\log2g\python.exe -m unittest discover -s .\Hyp-OCDiGCN-c\tests
```

测试主要覆盖双曲空间基础运算，例如 `expmap0` 投影合法性、庞加莱距离性质和可学习曲率范围。

