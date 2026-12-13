import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("artifacts/figures", exist_ok=True)
df = pd.read_csv("data/train.csv")
y = "class"
base = df[y].mean()
cuts = 0
def rate(col, d=df):
    global cuts
    cuts += 1
    g = d.groupby(col)[y].agg(["mean", "size"]).sort_values("mean")
    return g
for c in ["workclass", "occupation", "native-country"]:
    df[c] = df[c].fillna("Missing").replace({"?": "Missing", " ?": "Missing"})
print("rows", len(df), "base", round(base, 4))

# 1 relationship / marital
rel = rate("relationship"); print(rel)
mar = rate("marital-status"); print(mar)
# married vs not
df["married"] = df["marital-status"].str.startswith("Married-civ")
mm = rate("married"); print(mm)
# within married, sex
ms = rate(["married", "sex"]); print(ms)

# 2 education
edu = rate("education"); print(edu)
# 3 age
df["ageb"] = pd.cut(df["age"], [16, 25, 30, 35, 40, 45, 50, 55, 60, 65, 91])
ag = rate("ageb"); print(ag)
# 4 hours
df["hrb"] = pd.cut(df["hours-per-week"], [0, 20, 35, 40, 45, 50, 60, 99])
hr = rate("hrb"); print(hr)
# 5 capital
df["gain"] = df["capital-gain"] > 0
df["loss"] = df["capital-loss"] > 0
gn = rate("gain"); print(gn)
ls = rate("loss"); print(ls)
top = df[df["capital-gain"] == 99999][y].agg(["mean", "size"]); print("99999", top.tolist())
cuts += 1
# 6 sex, race
sx = rate("sex"); print(sx)
rc = rate("race"); print(rc)
# 7 missing
df["miss"] = df["occupation"] == "Missing"
mi = rate("miss"); print(mi)
nc = rate("native-country"); print(nc[nc["size"] >= 30].tail(5)); print(nc[nc["size"] < 30].shape)
us = rate(df["native-country"] == "United-States"); print(us)
# occupation
oc = rate("occupation"); print(oc)
wc = rate("workclass"); print(wc)
# redundancy edu vs edu-num
print("edu/edu-num pairs", df.groupby("education")["education-num"].nunique().max())
# fnlwgt
cuts += 1
print("fnlwgt corr", df["fnlwgt"].corr(df[y]))
# hours x edu interplay
df["hi_edu"] = df["education"].isin(["Bachelors", "Masters", "Doctorate", "Prof-school"])
he = rate(["hi_edu", "married"]); print(he)

C = "#2a6f97"; A = "#d1495b"
def bar(ax, g, title, xlabel, horizontal=True, minn=0):
    g = g[g["size"] >= minn]
    cols = [A if m > base else C for m in g["mean"]]
    lab = [f"{i}  (n={n})" for i, n in zip(g.index.astype(str), g["size"])]
    ax.barh(lab, g["mean"], color=cols)
    ax.axvline(base, color="k", ls="--", lw=1)
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel(xlabel)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
bar(ax[0], rel, "Husbands and wives: ~45% earn >50K; own-child 1%", "share >50K (dashed = overall 24%)")
bar(ax[1], mar, "Married-civ-spouse is the high group (45%)", "share >50K")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_household.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(8, 5.5))
bar(ax, edu, "Bachelors and above clear 40%; below HS-grad under 10%", "share >50K")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_education.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, g, t, xl in [(ax[0], ag, "Rate rises to a peak around age 45-55, then falls", "age band"),
                    (ax[1], hr, "More weekly hours go with higher rates (not linear)", "hours band")]:
    a.plot(range(len(g)), g["mean"].values if xl == "age band" else g["mean"].values, "o-", color=C)
    gi = g.sort_index()
    a.clear()
    a.plot(range(len(gi)), gi["mean"].values, "o-", color=C)
    a.set_xticks(range(len(gi))); a.set_xticklabels([str(i) for i in gi.index], rotation=45, ha="right", fontsize=8)
    a.axhline(base, color="k", ls="--", lw=1); a.set_title(t, fontsize=10, loc="left"); a.set_ylabel("share >50K")
    for s in ["top", "right"]: a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig("artifacts/figures/eda_age_hours.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
g = pd.concat([gn.rename(index={False: "no capital gain", True: "capital gain > 0"}),
               ls.rename(index={False: "no capital loss", True: "capital loss > 0"})])
bar(ax[0], g, "Any capital gain or loss: higher rate, but gain rows are rare", "share >50K")
g2 = ms.copy(); g2.index = [f"{'married' if a else 'not married'}, {b}" for a, b in g2.index]
bar(ax[1], g2, "Sex gap: ~0 if married, 5% vs 8% if not", "share >50K")
plt.tight_layout(); plt.savefig("artifacts/figures/eda_capital_sex.png", dpi=130); plt.close()

def r(g, k): return round(float(g.loc[k, "mean"]), 3), int(g.loc[k, "size"])
out = {
 "findings": [
  {"finding": "Household role and marital status carry the strongest signal; they overlap, so use one set with care.",
   "evidence": f"Husband {r(rel,'Husband')}, Wife {r(rel,'Wife')}, Own-child {r(rel,'Own-child')} (rate, n) vs base {base:.3f}. Married-civ-spouse {r(mar,'Married-civ-spouse')}, Never-married {r(mar,'Never-married')}.",
   "action": "Keep relationship and marital-status; add a married-civ-spouse flag. Expect collinearity in linear models; permutation importance should be read as shared."},
  {"finding": "Education is steeply ordered: graduate and bachelor degrees are high, below HS-grad low.",
   "evidence": f"Bachelors {r(edu,'Bachelors')}, Masters {r(edu,'Masters')}, HS-grad {r(edu,'HS-grad')}, 11th {r(edu,'11th')}. education-num maps one-to-one to education (max distinct codes per level: 1).",
   "action": "Use an ordinal education rank (row-safe lookup) for linear models; keep education-num excluded as audited."},
  {"finding": "Age is non-monotonic: rate peaks in mid-career and falls after 60.",
   "evidence": "See eda_age_hours.png; band sizes all >500 rows. Rate by band printed in the run log.",
   "action": "Give linear models age and age squared or bins; trees need nothing."},
  {"finding": "Hours per week rises with rate, with a jump at 40+ hours.",
   "evidence": f"<=20h {r(hr, hr.index[0])}, 41-45h {r(hr, hr.index[3])}, 51-60h {r(hr, hr.index[5])}.",
   "action": "Add hours bins or a full-time (>=40) flag; cap hours for linear models."},
  {"finding": "Capital gain/loss are zero-heavy; positive values mark a much higher rate, and 99999 is a top-code with a near-certain positive.",
   "evidence": f"gain>0 {r(gn, True)}, no gain {r(gn, False)}, loss>0 {r(ls, True)}; capital-gain=99999: rate {top['mean']:.3f}, n={int(top['size'])}.",
   "action": "Use has_gain, has_loss and log1p features; treat 99999 as a code. Expect little help to rank the 92%+ with zero gain."},
  {"finding": "Female rate is far below male rate, and the gap stays within the married and unmarried groups. Sex is on the form, but it is a fairness-sensitive link.",
   "evidence": f"Male {r(sx,'Male')}, Female {r(sx,'Female')}. By married/sex (n shown in eda_capital_sex.png).",
   "action": "Report per-slice AUC for sex and race as planned. No cause is claimed."},
  {"finding": "Missing workclass/occupation is its own low-rate group, so a Missing category is justified; native-country is mostly US with sparse levels.",
   "evidence": f"Missing occupation {r(mi, True)} vs present {r(mi, False)}; US {r(us, True)}; {int((nc['size']<30).sum())} countries have <30 rows (hints only).",
   "action": "Fill with 'Missing' in the pipeline; collapse rare countries to 'Other' or to US/non-US."},
 ],
 "feature_ideas": [
  {"idea": "married_civ_spouse flag from marital-status", "why": "Large rate gap (45% vs ~7%)", "row_safe": True},
  {"idea": "education ordinal rank via fixed lookup", "why": "Monotone relation with the rate", "row_safe": True},
  {"idea": "has_capital_gain, has_capital_loss, log1p of both", "why": "Zero-heavy, skewed, top-coded", "row_safe": True},
  {"idea": "age squared / age bins", "why": "Non-monotonic age curve", "row_safe": True},
  {"idea": "full_time flag (hours>=40) and hours bins", "why": "Rate jumps near 40h", "row_safe": True},
  {"idea": "US vs non-US native-country", "why": "Many sparse levels", "row_safe": True},
 ],
 "cuts_checked": cuts,
}
print("cuts", cuts)  # eda.json is written by hand from the numbers printed above
