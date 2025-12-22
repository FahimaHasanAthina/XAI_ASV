import pandas as pd
import matplotlib.pyplot as plt
from functools import reduce
import numpy as np

gradcamplus_70 = pd.read_csv('demo_runs\\avg_coverage_70.csv')
gradcamplus_80 = pd.read_csv('demo_runs\\avg_coverage_80.csv')
gradcamplus_90 = pd.read_csv('demo_runs\\avg_coverage_90.csv')
gradcamplus_95 = pd.read_csv('demo_runs\\avg_coverage_95.csv')
lrp_70 = pd.read_csv('demo_runs\\lrp_avg_coverage_70.csv')
lrp_80 = pd.read_csv('demo_runs\\lrp_avg_coverage_80.csv')
lrp_90 = pd.read_csv('demo_runs\\lrp_avg_coverage_90.csv')
lrp_95 = pd.read_csv('demo_runs\\lrp_avg_coverage_95.csv')

gradcamplus = [gradcamplus_70, gradcamplus_80, gradcamplus_90, gradcamplus_95]

gradcamplus = [
    d.rename(columns={d.columns[1]: f"avg_cov_{i+1}"})
    for i, d in enumerate(gradcamplus)
]

gradcamplus = reduce(lambda l, r: l.merge(r, on="episode", how="outer"), gradcamplus)
# print(gradcamplus.head())


lrp = [lrp_70, lrp_80, lrp_90, lrp_95]

lrp = [
    d.rename(columns={d.columns[1]: f"avg_cov_{i+1}"})
    for i, d in enumerate(lrp)
]

lrp = reduce(lambda l, r: l.merge(r, on="episode", how="outer"), lrp)
print(lrp.head())


# thresholds = np.array([70, 80, 90, 95])
# cov_cols = [f"avg_cov_{i}" for i in range(1, 5)]

# plt.figure(figsize=(15, 10))

# # ---- LRP: plot every episode ----
# for _, row in lrp.iterrows():
#     plt.plot(
#         thresholds,
#         row[cov_cols].values.astype(float),
#         alpha=0.5,
#         linewidth=1,
#         label="_nolegend_"
#     )

# # ---- GradCAM++: plot every episode ----
# for _, row in gradcamplus.iterrows():
#     plt.plot(
#         thresholds,
#         row[cov_cols].values.astype(float),
#         alpha=0.5,
#         linewidth=1,
#         linestyle="--",
#         label="_nolegend_"
#     )

# # Dummy handles for legend
# plt.plot([], [], linewidth=2, label="LRP (100 episodes)")
# plt.plot([], [], linestyle="--", linewidth=2, label="GradCAM++ (100 episodes)")

# plt.xlabel("Threshold")
# plt.ylabel("Coverage (%)")
# plt.title("Coverage vs Threshold (All 100 Episodes)")
# plt.grid(True, alpha=0.3)
# plt.legend()
# plt.tight_layout()
# plt.show()

# ---------------- Plot settings ----------------
thresholds = np.array([70, 80, 90, 95])
cov_cols = [f"avg_cov_{i}" for i in range(1, 5)]
x = np.arange(len(thresholds))

plt.figure(figsize=(15, 10))

box_width = 0.3
offset = 0.18

# Consistent colors
lrp_color = "#1f77b4"        # blue
grad_color = "#ff7f0e"       # orange

# ---------------- Box plots ----------------
for i, col in enumerate(cov_cols):
    # LRP box
    plt.boxplot(
        lrp[col].astype(float),
        positions=[x[i] - offset],
        widths=box_width,
        patch_artist=True,
        boxprops=dict(facecolor=lrp_color, alpha=0.8),
        medianprops=dict(color="black", linewidth=4),
        whiskerprops=dict(linewidth=3),
        capprops=dict(linewidth=3),
        flierprops=dict(marker='o', markersize=6, alpha=1),
        showfliers=True
    )

    # GradCAM++ box
    plt.boxplot(
        gradcamplus[col].astype(float),
        positions=[x[i] + offset],
        widths=box_width,
        patch_artist=True,
        boxprops=dict(facecolor=grad_color, alpha=0.8),
        medianprops=dict(color="black", linewidth=4),
        whiskerprops=dict(linewidth=3),
        capprops=dict(linewidth=3),
        flierprops=dict(marker='o', markersize=6, alpha=1),
        showfliers=True
    )

# ---------------- Legend (manual handles) ----------------
from matplotlib.patches import Patch
legend_handles = [
    Patch(facecolor=lrp_color, edgecolor='black', label='LRP'),
    Patch(facecolor=grad_color, edgecolor='black', label='GradCAM++')
]

plt.legend(handles=legend_handles, prop={'weight': 'bold', 'size': 24})

# ---------------- Labels & formatting (bold) ----------------
plt.xticks(x, thresholds, fontsize=24)
plt.yticks(fontsize=24)

plt.xlabel("Threshold", fontsize=26, fontweight='bold')
plt.ylabel("Coverage", fontsize=26, fontweight='bold')
# plt.title("Box Plot of Coverage Across Thresholds",
#           fontsize=26)

plt.grid(True, axis="y", alpha=0.6)
plt.tight_layout()
plt.show()