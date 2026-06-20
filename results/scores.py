import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_binary_classification(csv_path, true_col_idx=1, pred_col_idx=3,
                                   pos_label=1, threshold=0.5):
    """
    计算二分类常见评估指标，其中 F1 使用 F1-macro。
    
    :param csv_path: CSV文件路径
    :param true_col_idx: 真实标签列索引，默认1，即第2列
    :param pred_col_idx: 预测值列索引，默认3，即第4列
    :param pos_label: 正类标签，默认1
    :param threshold: 概率转硬标签的阈值，默认0.5
    """

    # 1. 读取数据
    df = pd.read_csv(csv_path)

    y_true = df.iloc[:, true_col_idx]
    y_pred = df.iloc[:, pred_col_idx]

    # 2. 数据清洗
    data = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred
    })

    data["y_true"] = pd.to_numeric(data["y_true"], errors="coerce")
    data["y_pred"] = pd.to_numeric(data["y_pred"], errors="coerce")

    data = data.dropna(subset=["y_true", "y_pred"])

    y_true = data["y_true"].values.astype(int)
    y_pred = data["y_pred"].values

    # 3. 判断预测值是概率还是硬标签
    is_probability = np.any((y_pred > 0) & (y_pred < 1))

    if is_probability:
        print(f"💡 检测到预测值为概率值，将使用阈值 {threshold} 转换为硬标签计算部分指标。")
        y_pred_hard = (y_pred >= threshold).astype(int)
    else:
        y_pred_hard = y_pred.astype(int)

    # 4. 计算核心指标
    acc = accuracy_score(y_true, y_pred_hard)

    # 正类 Precision / Recall
    prec = precision_score(
        y_true,
        y_pred_hard,
        pos_label=pos_label,
        zero_division=0
    )

    rec = recall_score(
        y_true,
        y_pred_hard,
        pos_label=pos_label,
        zero_division=0
    )

    # F1-macro：分别计算每个类别的 F1，再做算术平均
    f1_macro = f1_score(
        y_true,
        y_pred_hard,
        average="macro",
        zero_division=0
    )

    # 为了防止测试集中缺少某一类导致 confusion_matrix 不是 2x2
    cm = confusion_matrix(y_true, y_pred_hard, labels=[0, 1])

    # 混淆矩阵结构: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # ROC-AUC 必须使用原始概率值
    roc_auc = "N/A (需要原始概率值)"
    if is_probability:
        try:
            roc_auc = roc_auc_score(y_true, y_pred)
        except ValueError as e:
            roc_auc = f"N/A ({str(e)})"

    # 5. 格式化输出
    print("\n" + "=" * 42)
    print("📊 二分类模型评估指标")
    print("=" * 42)
    print(f"Accuracy       (准确率)        : {acc:.4f}")
    print(f"Precision      (正类精确率)    : {prec:.4f}")
    print(f"Recall         (正类召回率)    : {rec:.4f}")
    print(f"F1-macro       (宏平均F1分数)  : {f1_macro:.4f}")
    print(f"Specificity    (特异度)        : {specificity:.4f}")
    print(f"ROC-AUC                         : {roc_auc if isinstance(roc_auc, float) else roc_auc}")

    print("\n混淆矩阵 (Actual vs Predicted):")
    print(f"           Pred: 0    1")
    print(f"True: 0  [{cm[0, 0]:>4}, {cm[0, 1]:>4}]  (TN, FP)")
    print(f"      1  [{cm[1, 0]:>4}, {cm[1, 1]:>4}]  (FN, TP)")

    print("\n📝 详细分类报告:")
    print(classification_report(
        y_true,
        y_pred_hard,
        labels=[0, 1],
        target_names=["Class 0 (负类)", "Class 1 (正类)"],
        zero_division=0
    ))

    print("=" * 42)

    # 返回字典方便后续调用
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_macro": f1_macro,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "confusion_matrix": cm
    }


# ================= 使用示例 =================
if __name__ == "__main__":
    results = evaluate_binary_classification(
        r"hdfs_ablation_only\tables\scores_cinit_fixed_5_test.csv"
    )