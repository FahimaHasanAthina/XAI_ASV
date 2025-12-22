import numpy as np
from scipy.stats import ttest_rel
import pandas as pd
from functools import reduce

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

thresholds = [70, 80, 90, 95]
cov_cols = [f"avg_cov_{i}" for i in range(1, 5)]

results = []

for th, col in zip(thresholds, cov_cols):

    # Drop NaNs and align episodes
    y = gradcamplus[col].astype(float)
    x = lrp[col].astype(float)
    mask = (~x.isna()) & (~y.isna())
    x, y = x[mask], y[mask]

    # ---------------- Two-tailed paired t-test ----------------
    t_stat, p_two = ttest_rel(x, y, alternative="two-sided")

    # ---------------- One-tailed (directional) ----------------
    # H1: LRP > GradCam++
    t_stat_dir, p_one = ttest_rel(lrp[col], gradcamplus[col], alternative="greater")

    results.append({
        "Threshold": th,
        "Mean GradCAM++ (G)": y.mean(),
        "Mean LRP (L)": x.mean(),
        "Mean Diff (L-G)": x.mean() - y.mean(),
        "p-value (one-tailed, L > G)": p_one,
        "p-value (two-tailed)": p_two
    })

# Convert to DataFrame
results_df = pd.DataFrame(results)
print(results_df)
results_df.to_csv("p_values.csv", index=False)