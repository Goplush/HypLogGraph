import pandas as pd

def analyze_y_by_series(csv_path, x_threshold=100):
    """
    按 series 分组，筛选 x > x_threshold 的点，
    计算每种对比项中 y 值的均值和方差。

    :param csv_path: CSV 文件路径
    :param x_threshold: x 的筛选阈值，默认 100
    :return: 统计结果 DataFrame
    """

    # 1. 读取 CSV
    df = pd.read_csv(csv_path)

    # 2. 检查必要列是否存在
    required_cols = ["series", "x", "y", "x_label", "y_label"]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"CSV 缺少必要列: {missing_cols}")

    # 3. 转换 x、y 为数值类型
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    # 4. 删除无效数据
    df = df.dropna(subset=["series", "x", "y"])

    # 5. 筛选 x > 阈值 的点
    filtered_df = df[df["x"] > x_threshold]

    if filtered_df.empty:
        print(f"筛选后没有满足 x > {x_threshold} 的数据。")
        print("如果你的 x 值确实在 0 到 1 之间，请检查是否应该使用 x_threshold=0.100。")
        return pd.DataFrame()

    # 6. 按 series 分组，计算 y 的均值和方差
    result = (
        filtered_df
        .groupby("series")["y"]
        .agg(
            count="count",
            y_mean="mean",
            y_var="var"
        )
        .reset_index()
    )

    # 7. 输出结果
    print("\n按对比项统计 y 值结果：")
    print(result)

    # 8. 可选：保存结果
    result.to_csv("y_statistics_by_series.csv", index=False, encoding="utf-8-sig")

    return result


# ================= 使用示例 =================
if __name__ == "__main__":
    csv_path = r"hdfs_ablation_only\figures\val_ap_cinit.csv"  # 修改为你的 CSV 文件路径

    results = analyze_y_by_series(
        csv_path,
        x_threshold=100
    )