import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
os.makedirs("artifacts/figures", exist_ok=True)
df = pd.read_csv("data/train.csv")
y = "survived"
cuts = 0
def rate(g):
    global cuts
    cuts += 1
    t = df.groupby(g)[y].agg(["mean", "size"]).round(3)
    print(t, "\n")
    return t

print("rows", len(df), "pos", df[y].mean().round(3))
sex = rate("sex"); pc = rate("pclass")
sp = rate(["sex", "pclass"])
df["title"] = df.name.str.extract(r",\s*([^\.]+)\.")[0].str.strip()
df["title"] = df.title.where(df.title.map(df.title.value_counts()) >= 30, "Rare")
ti = rate("title")
df["agebin"] = pd.cut(df.age, [0, 5, 12, 18, 30, 45, 60, 100])
ab = rate("agebin")
df["age_na"] = df.age.isna().astype(int); rate("age_na")
df["fam"] = (df.sibsp + df.parch).clip(upper=5); fm = rate("fam")
rate("embarked")
df["has_cabin"] = df.cabin.notna().astype(int); rate("has_cabin")
rate(["pclass", "has_cabin"])
df["tsize"] = df.groupby("ticket").ticket.transform("size").clip(upper=5); ts = rate("tsize")
df["fare_q"] = pd.qcut(df.fare, 5, duplicates="drop"); rate("fare_q")
print(df.groupby("pclass").fare.median())
print("fare==0 rows", (df.fare == 0).sum())
rate(["sex", "agebin"])
df["hd_na"] = df["home.dest"].isna().astype(int); rate("hd_na")
# within-class fare effect
for c in [1, 2, 3]:
    cuts += 1
    s = df[df.pclass == c]
    print(c, "corr fare-surv", s[[y, "fare"]].corr().iloc[0, 1].round(3), len(s))
# ticket-mates share fate? (descriptive only, uses labels, not a feature)
cuts += 1
g = df.groupby("ticket")[y].agg(["sum", "size"]); g = g[g["size"] > 1]
loo = (g["sum"] - 0) / g["size"]
print("multi-row tickets", len(g), "share all-same-fate", ((g["sum"] == 0) | (g["sum"] == g["size"])).mean().round(3))

C = "#2a6f97"; D = "#c8553d"
def bar(ax, t, title, xl):
    ax.bar([str(i) for i in t.index], t["mean"], color=C)
    for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
        ax.text(i, m + .01, f"n={n}", ha="center", fontsize=8)
    ax.axhline(df[y].mean(), color="gray", ls="--", lw=1)
    ax.set_title(title, fontsize=10); ax.set_xlabel(xl); ax.set_ylabel("survival rate"); ax.set_ylim(0, 1.05)

fig, ax = plt.subplots(figsize=(6, 4))
p = sp["mean"].unstack(); n = sp["size"].unstack()
x = np.arange(3)
ax.bar(x - .2, p.loc["female"], .4, color=C, label="female")
ax.bar(x + .2, p.loc["male"], .4, color=D, label="male")
ax.set_xticks(x); ax.set_xticklabels(["1st", "2nd", "3rd"]); ax.legend()
ax.set_title("Women survive far more than men in every class", fontsize=10)
ax.set_ylabel("survival rate"); ax.set_xlabel("class"); ax.set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig("artifacts/figures/eda_sex_class.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
bar(ax, ab, "Only under-5s clearly beat average; over-60s do worst (n=26)", "age bin")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_age.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
bar(ax, fm, "Survival peaks at family size 1-3 aboard, drops for 0 and 4+", "sibsp+parch (capped 5)")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_family.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
bar(ax, ti, "Title carries sex and age signal: Mr lowest, Mrs/Miss highest", "title")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_title.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
bar(ax, ts, "Ticket group size 2-4 survives more than solo travellers", "rows sharing ticket (capped 5)")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_ticket_group.png", dpi=130); plt.close()
print("cuts", cuts)
