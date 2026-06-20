# Hyp-OCDiGCN-c

Hyp-OCDiGCN-c is an experimental log-graph anomaly detection project rebuilt from the Logs2Graph/OCDiGCN idea. It keeps the log-graph construction pipeline and the DiGCN encoder backbone, while extending the original SVDD detection head into three variants:

- Euclidean SVDD;
- fixed-curvature Poincare-ball SVDD;
- learnable-curvature Poincare-ball SVDD.

HDFS is the default primary dataset. The project also provides main-experiment entry points for Hadoop, Thunderbird, and HDFSv3 TraceBench, plus HDFS/HDFSv3 mechanism-analysis experiments. Generated graphs, caches, tables, and figures are written only to the selected output directory. The original `Logs2Graph-main` source tree is not modified.

## Project Layout

```text
Hyp-OCDiGCN-c/
  scripts/
    run_hdfs_all.py                         # HDFS main experiments + full ablation
    run_hdfs_ablation_only.py               # HDFS ablation-only experiments
    run_hadoop_main.py                      # Hadoop main experiments
    run_thunderbird_main.py                 # Thunderbird main experiments
    run_hdfsv3_main.py                      # HDFSv3 TraceBench main experiments
    run_hdfs_hdfsv3_mechanism_experiments.py# structure and distance mechanism experiments
    calc_hdfs_hdfsv3_graph_norms.py         # trained embedding norm statistics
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

## Environment

Using the existing `log2g` conda environment is recommended. Dependency versions mirror `Logs2Graph-main/requirements.txt`:

```powershell
pip install -r .\Hyp-OCDiGCN-c\requirements.txt
```

Main dependencies:

```text
torch
pandas
scikit-learn
matplotlib
networkx
numpy
scipy
```

## Data Paths

Default source data path for HDFS, Hadoop, and Thunderbird:

```text
Logs2Graph-main/Data
```

HDFS requires:

```text
Logs2Graph-main/Data/HDFS/HDFS.log_structured.csv
Logs2Graph-main/Data/HDFS/anomaly_label.csv
Logs2Graph-main/Data/Gloves/Results/EmbeddingDict_HDFS.json
```

Hadoop and Thunderbird use the Raw graph files already generated in Logs2Graph.

HDFSv3 TraceBench must be passed as a separate source directory, for example:

```text
Logs2Graph-main/Data/HDFS_v3_TraceBench
```

or:

```text
D:\data\Downloads\HDFS_v3_TraceBench
```

## HDFS Main Experiments and Full Ablation

Full run:

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_all.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hdfs_full `
  --epochs 150 `
  --batch-size 64 `
  --ablation full `
  --device cuda
```

Default settings:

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

Split strategy:

- normal graphs are split into train/validation/test with a `70/15/15` ratio;
- anomalous graphs are excluded from training by default and split into validation/test with a `50/50` ratio;
- the training-contamination ablation injects anomalous graphs into the training split according to the selected contamination ratio.

Main runs:

```text
main_euclidean
main_poincare_fixed_c1
main_poincare_learnable_c1
```

Full ablation runs:

```text
cinit_fixed_*       # curvature sensitivity with fixed c
cinit_learnable_*   # learnable-curvature initialization sensitivity
dim_*               # embedding dimension ablation, based on fixed-curvature Hyp-SVDD
contam_*            # training contamination ablation, based on fixed-curvature Hyp-SVDD
```

## Ablation-Only Run

If the main experiments have already been completed and only the ablations need to be rerun:

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hdfs_ablation_only.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hdfs_ablation_only `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

This entry point runs 19 ablation experiments:

```text
c_init:        10 runs, fixed curvature vs learnable curvature
hidden_dim:     4 runs, fixed-curvature Hyp-SVDD
contamination:  5 runs, fixed-curvature Hyp-SVDD
```

## Smoke Test

Use this command to verify the code, dependencies, data paths, and output pipeline:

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

The smoke test is only for checking the execution path. It should not be used as a paper result.

## Supplementary Dataset Main Experiments

Hadoop:

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_hadoop_main.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\hadoop_main `
  --num-graphs all `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

Thunderbird:

```powershell
D:\programs\miniconda3\envs\log2g\python.exe .\Hyp-OCDiGCN-c\scripts\run_thunderbird_main.py `
  --source-data .\Logs2Graph-main\Data `
  --output-dir .\results\thunderbird_main `
  --num-graphs all `
  --epochs 150 `
  --batch-size 64 `
  --device cuda
```

HDFSv3 TraceBench:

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

HDFS and HDFSv3 graphs have different semantics. HDFS graphs are block-level log-template transition graphs, while HDFSv3 graphs are task-level trace dependency graphs. HDFSv3 is therefore better treated as a supplementary structured system-behavior graph dataset, not as an isomorphic replication of HDFS v1.

## Mechanism Experiments

The mechanism experiments analyze the suitability of Hyp-SVDD. They are not replacements for the main detection-performance experiments. They contain two parts:

- Experiment 1 computes graph-structure metrics: `eta`, `delta`, and `delta_over_diameter`;
- Experiment 2 compares the trained distances from normal/anomalous samples to the normal cluster center, including distance difference, ratio, and standardized separation.

Run:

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

Output tables:

```text
tables/experiment1_graph_structure_summary.csv
tables/experiment1_graph_structure_details.csv
tables/experiment2_center_distance_summary.csv
tables/experiment2_center_distance_details.csv
```

## Trained Embedding Norm Statistics

This script computes class-wise L2 norms of trained graph-level embeddings:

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

The script reports norms of graph-level encoder outputs after training. For hyperbolic heads, it also reports norms after the exponential map into the Poincare ball.

## Output Files

Each experiment output directory usually contains:

```text
cache/                         # graph cache
tables/runs.csv                # final metrics for each run
tables/epochs.csv              # per-epoch loss and validation/test metrics
tables/ablation_summary.csv    # ablation summary
tables/scores_<run_id>_val.csv # per-graph validation scores
tables/scores_<run_id>_test.csv# per-graph test scores
figures/*.svg                  # paper figures
figures/*.png                  # PNG copies
figures/*.csv                  # raw data used by each figure
```

Main figures include:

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

For ablation-only runs, main ROC/PR figures are not generated; only ablation-related figures are produced.

## Notes on Interpretation

- Main experiments select the best epoch by validation AP. The test set is used only for final evaluation.
- The anomaly score of Hyp-SVDD is the Poincare distance from a sample to the trained normal center, not the distance from the sample to the origin.
- Learnable curvature is constrained to `[c_min, c_max]` through a sigmoid mapping. A lightweight curvature regularizer can be used to stabilize training.
- HDFSv3 graphs are built from trace parent-child dependencies and often form tree or forest structures. This differs from HDFS block-level log-template transition graphs.
- `num-graphs all` can substantially increase graph generation and training time. Run a small smoke test first to verify the environment.

## Unit Tests

```powershell
D:\programs\miniconda3\envs\log2g\python.exe -m unittest discover -s .\Hyp-OCDiGCN-c\tests
```

The tests mainly cover hyperbolic-space primitives, including `expmap0` projection validity, Poincare distance properties, and the learnable-curvature range.

