from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

output_dir = Path(__file__).resolve().parent / "outputs" / "analysis_results"

reg = pd.read_csv(output_dir / "regression_metrics.csv")
clf = pd.read_csv(output_dir / "classification_metrics.csv")

plt.style.use("ggplot")

reg_names = ["Linear Regression", "Random Forest", "GBT"]
clf_names = ["Logistic Regression", "Random Forest", "GBT"]

colors = ["#5470C6", "#91CC75", "#EE6666"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

bars = axes[0].bar(reg_names, reg["rmse"], color=colors)
axes[0].set_title("Regression models: RMSE")
axes[0].set_ylabel("RMSE")
axes[0].set_ylim(0, 1.5)
axes[0].bar_label(bars, fmt="%.4f")
axes[0].axhline(
    1.2679518797,
    linestyle="--",
    color="black",
    label="Baseline"
)
axes[0].legend()

bars = axes[1].bar(reg_names, reg["r2"], color=colors)
axes[1].set_title("Regression models: R-squared")
axes[1].set_ylabel("R-squared")
axes[1].set_ylim(0, 0.5)
axes[1].bar_label(bars, fmt="%.4f")

fig.tight_layout()
fig.savefig(
    output_dir / "regression_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))

metrics = ["accuracy", "precision", "recall", "f1"]
metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
x = np.arange(len(metrics))
width = 0.25

for i in range(len(clf)):
    values = clf.loc[i, metrics].astype(float).values
    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=clf_names[i],
        color=colors[i]
    )
    ax.bar_label(bars, fmt="%.3f", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metric_names)
ax.set_ylim(0, 1)
ax.set_ylabel("Metric value")
ax.set_title("Classification models comparison")
ax.legend()

fig.tight_layout()
fig.savefig(
    output_dir / "classification_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for i, ax in enumerate(axes):
    row = clf.iloc[i]
    matrix = np.array([
        [row["tn"], row["fp"]],
        [row["fn"], row["tp"]]
    ], dtype=int)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=clf["tn"].max())
    ax.grid(False)
    for r in range(2):
        for c in range(2):
            ax.text(
                c, r, str(matrix[r, c]),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if matrix[r, c] > 10000 else "black"
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(clf_names[i])

fig.tight_layout()
fig.savefig(
    output_dir / "confusion_matrices.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

bars = axes[0].bar(
    reg_names,
    reg["training_time"],
    color=colors
)
axes[0].set_title("Regression training time")
axes[0].set_ylabel("Seconds")
axes[0].set_ylim(0, 30)
axes[0].bar_label(bars, fmt="%.2f")

bars = axes[1].bar(
    clf_names,
    clf["training_time"],
    color=colors
)
axes[1].set_title("Classification training time")
axes[1].set_ylabel("Seconds")
axes[1].set_ylim(0, 30)
axes[1].bar_label(bars, fmt="%.2f")

fig.tight_layout()
fig.savefig(
    output_dir / "training_time.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close(fig)

print("All charts successfully saved:")
for path in sorted(output_dir.glob("*.png")):
    print(path.name)