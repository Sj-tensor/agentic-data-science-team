import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

os.makedirs("artifacts/figures", exist_ok=True)
df = pd.read_csv("data/train.csv")
y = df["benign"]
feats = [c for c in df.columns if c != "benign"]
BEN, MAL = "#2a7ab0", "#c8553d"
cuts = 0

# 1. single-feature AUC (8 cuts)
aucs = {}
for c in feats:
    a = roc_auc_score(y, df[c])
    aucs[c] = max(a, 1 - a)
    cuts += 1
aucs = dict(sorted(aucs.items(), key=lambda kv: -kv[1]))
print("single-feature AUC (direction-free):", {k: round(v, 4) for k, v in aucs.items()})
print("direction: higher value => ", {c: ("benign" if roc_auc_score(y, df[c]) > .5 else "malignant") for c in feats})

fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(list(aucs)[::-1], list(aucs.values())[::-1], color=BEN)
ax.axvline(0.5, color="grey", ls="--")
ax.set_xlim(0.4, 1)
ax.set_xlabel("single-column ROC AUC (train rows)")
ax.set_title("Every measurement alone ranks well; concave points is best (0.96)")
fig.tight_layout(); fig.savefig("artifacts/figures/eda_single_auc.png", dpi=130); plt.close(fig)

# 2. correlation (28 pairs, Spearman)
corr = df[feats].corr(method="spearman")
cuts += 28
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:]]
pairs.sort(key=lambda t: -abs(t[2]))
print("top spearman pairs:", [(a, b, round(r, 3)) for a, b, r in pairs[:6]])
print("weakest-with-others: texture/smoothness pairs:",
      [(a, b, round(r, 3)) for a, b, r in pairs if "mean_texture" in (a, b)][:7])
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
short = [c.replace("mean_", "") for c in feats]
ax.set_xticks(range(8)); ax.set_xticklabels(short, rotation=45, ha="right")
ax.set_yticks(range(8)); ax.set_yticklabels(short)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, shrink=.8)
ax.set_title("Radius, perimeter and area are one signal (rho ~1.0)")
fig.tight_layout(); fig.savefig("artifacts/figures/eda_correlation.png", dpi=130); plt.close(fig)

# 3. benign rate by quartile of top features (3 features x 4 bins = 12 cuts counted as 3 features)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, c in zip(axes, ["mean_concave_points", "mean_texture", "mean_smoothness"]):
    q = pd.qcut(df[c], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    g = df.groupby(q, observed=True)["benign"].agg(["mean", "size"])
    cuts += 4
    print(c, "benign rate by quartile:", g.round(3).to_dict("index"))
    ax.bar(g.index.astype(str), g["mean"], color=BEN)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, m + .02, f"n={n}", ha="center", fontsize=8)
    ax.set_title(c.replace("mean_", ""), fontsize=10)
    ax.set_ylim(0, 1.1)
axes[0].set_ylabel("share benign")
fig.suptitle("Benign share falls from 100% to 2% across concave-points quartiles; texture, smoothness weaker", fontsize=10)
fig.tight_layout(); fig.savefig("artifacts/figures/eda_quartiles.png", dpi=130); plt.close(fig)

# 4. scatter of the two most informative, less redundant columns
fig, ax = plt.subplots(figsize=(6.5, 5))
for v, col, lab in [(1, BEN, "benign"), (0, MAL, "malignant")]:
    s = df[df.benign == v]
    ax.scatter(s["mean_radius"], s["mean_concave_points"], s=14, alpha=.7, c=col, label=f"{lab} (n={len(s)})")
ax.set_xlabel("mean radius"); ax.set_ylabel("mean concave points"); ax.legend()
ax.set_title("Two columns separate most rows; an overlap band remains")
fig.tight_layout(); fig.savefig("artifacts/figures/eda_scatter.png", dpi=130); plt.close(fig)

# 5. zeros and skew
for c in ["mean_concavity", "mean_concave_points"]:
    z = df[c] == 0
    cuts += 1
    print(c, "exact zeros:", int(z.sum()), "benign rate among zeros:", round(y[z].mean(), 3) if z.sum() else None)
sk = df[feats].skew().round(2)
print("skew:", sk.to_dict())
cuts += 8
print("skew of log(area):", round(float(np.log(df.mean_area).skew()), 2))

# 6. overlap band: share of rows in the two-feature scatter where class is mixed
# simple 2-feature logistic CV AUC to see how far two columns go
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for cols in (["mean_concave_points", "mean_radius"], feats):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    s = cross_val_score(m, df[cols], y, cv=cv, scoring="roc_auc")
    cuts += 1
    print(len(cols), "col LR 5-fold AUC (train only, for orientation):", round(s.mean(), 4), "+-", round(s.std(ddof=1) / np.sqrt(5), 4))
print("cuts_checked:", cuts)
