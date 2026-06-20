import pandas as pd
import matplotlib.pyplot as plt

# 1. 读取 CSV 文件
csv_path = r"hdfsv3_100000\figures\pr_main.csv"  # 修改为你的 CSV 文件路径
df = pd.read_csv(csv_path)

# 2. 确保 x、y 是数值类型
df["x"] = pd.to_numeric(df["x"], errors="coerce")
df["y"] = pd.to_numeric(df["y"], errors="coerce")

# 3. 去除无效数据
df = df.dropna(subset=["series", "x", "y"])

# 4. 筛选 x 和 y 都大于 0.75 的点
filtered_df = df[
    (df["x"] > 0.75) &
    (df["y"] > 0.75) &
    (df["x"] <= 1.0) &
    (df["y"] <= 1.0)
]

# 5. 获取坐标轴名称
x_label = df["x_label"].iloc[0] if "x_label" in df.columns else "x"
y_label = df["y_label"].iloc[0] if "y_label" in df.columns else "y"

# 6. 绘制散点图
plt.figure(figsize=(8, 6))

for series_name, group in filtered_df.groupby("series"):
    max_xy_sum = (group["x"] + group["y"]).max()

    plt.scatter(
        group["x"],
        group["y"],
        label=f"{series_name} (max(x+y)={max_xy_sum:.4f})",
        alpha=0.75,
        s=50
    )

# 7. 设置坐标轴范围，只显示 (0.7, 1] 区间
plt.xlim(0.75, 1.0)
plt.ylim(0.75, 1.0)

plt.xlabel(x_label)
plt.ylabel(y_label)
plt.title("Plot of Points with x > 0.75 and y > 0.75")

plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

# 8. 保存并显示图像
plt.savefig("filtered_scatter.png", dpi=300)
plt.show()