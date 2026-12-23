"""Rank likely causes of rejects. Usage: python analyze.py data/batches.csv"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

NUM, CAT = ["temperature", "pressure", "speed"], ["operator", "lot"]
FACTORS = NUM + CAT

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/batches.csv")
os.makedirs("reports", exist_ok=True)
y = (df.rejects / df.units).to_numpy()
w = df.units.to_numpy()
X = pd.get_dummies(df[FACTORS], columns=CAT, dtype=float)
cols = {f: [c for c in X if c == f or c.startswith(f + "_")] for f in FACTORS}

def fit(Xa, ya, wa, seed):
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=15,
                                 max_features=0.7, random_state=seed,
                                 n_jobs=-1).fit(Xa, ya, sample_weight=wa)

def mse(m, Xa, ya, wa):
    return np.average((ya - m.predict(Xa)) ** 2, weights=wa)

# 1. Importance: how much worse is prediction on unseen batches without the factor?
runs = []
for s in range(20):
    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=s)
    full = mse(fit(X.iloc[tr], y[tr], w[tr], s), X.iloc[te], y[te], w[te])
    row = {}
    for f in FACTORS:
        Xd = X.drop(columns=cols[f])
        m = fit(Xd.iloc[tr], y[tr], w[tr], s)
        row[f] = (mse(m, Xd.iloc[te], y[te], w[te]) - full) / full * 100
    runs.append(row)
imp = pd.DataFrame(runs)
top3 = imp.rank(axis=1, ascending=False).le(3) & imp.gt(1)

# 2. Adjusted effect: change one factor, keep everything else as recorded
def effect(model, data, f):
    if f in NUM:
        settings = [{f: v} for v in np.quantile(df[f], np.linspace(.05, .95, 13))]
    else:
        settings = [{c: float(c == k) for c in cols[f]} for k in cols[f]]
    p = [model.predict(data.assign(**s)).mean() for s in settings]
    return max(p) / min(p)

boot = {f: [] for f in FACTORS}
rng = np.random.default_rng(0)
for b in range(60):
    i = rng.integers(0, len(df), len(df))
    m = fit(X.iloc[i], y[i], w[i], b)
    for f in FACTORS:
        boot[f].append(effect(m, X, f))

res = pd.DataFrame({
    "error_increase_%": imp.mean(),
    "top3_share_%": top3.mean() * 100,
    "worst_vs_best": {f: np.median(v) for f, v in boot.items()},
    "low": {f: np.quantile(v, .025) for f, v in boot.items()},
    "high": {f: np.quantile(v, .975) for f, v in boot.items()},
}).sort_values("error_increase_%", ascending=False).round(2)
res["verdict"] = np.select(
    [res["top3_share_%"] >= 80, res["top3_share_%"] >= 40],
    ["Likely cause", "Possible"], "Weak evidence")
res.to_csv("reports/ranking.csv")

# 3. Charts
def rate(groups):
    g = df.groupby(groups, observed=True)[["rejects", "units"]].sum()
    return g.rejects / g.units * 100

res["error_increase_%"][::-1].plot.barh(title="Which factor matters most?")
plt.xlabel("% increase in error when removed")
plt.tight_layout(); plt.savefig("reports/importance.png", dpi=120); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, f in zip(ax.flat, FACTORS):
    rate(pd.qcut(df[f], 8) if f in NUM else f).plot.bar(ax=a, title=f)
    a.set_ylabel("reject %"); a.set_xlabel("")
# Interaction view: pressure x speed
h = rate([pd.qcut(df.pressure, 4, labels=["low", "mid-low", "mid-high", "high"]),
          pd.qcut(df.speed, 4, labels=["slow", "mid-slow", "mid-fast", "fast"])]).unstack()
a = ax.flat[5]
im = a.imshow(h, cmap="Reds")
a.set_xticks(range(4), h.columns); a.set_yticks(range(4), h.index)
a.set_title("reject %: pressure x speed"); fig.colorbar(im, ax=a)
plt.tight_layout(); plt.savefig("reports/reject_rates.png", dpi=120); plt.close()

# 4. Report
lines = ["# Reject cause report", "",
         f"{len(df)} batches, overall reject rate {df.rejects.sum()/df.units.sum():.2%}.", "",
         "| Rank | Factor | Verdict | In top 3 | Worst vs best (95% interval) |",
         "|---|---|---|---|---|"]
for n, (f, r) in enumerate(res.iterrows(), 1):
    lines.append(f"| {n} | {f} | {r.verdict} | {r['top3_share_%']:.0f}% | "
                 f"{r.worst_vs_best}x ({r.low}-{r.high}) |")
lines += ["", "![importance](importance.png)", "![rates](reject_rates.png)", "",
          "## How to read this",
          "- Worst vs best is the model's reject-rate ratio between the worst and best setting, "
          "holding other factors as recorded. It is always at least 1, even for noise.",
          "- These are associations, not proof.", "",
          "## Experiment to confirm",
          "1. Run a 2x2x2 trial: temperature (normal/high), lot (suspect/good), "
          "pressure (normal/low), with speed held high.",
          "2. Randomise the run order and use the same operator.",
          "3. Repeat each of the 8 combinations at least 3 times (24 batches).",
          "4. A cause is confirmed if rejects rise and fall when you switch it on and off."]
open("reports/report.md", "w").write("\n".join(lines) + "\n")
print(res.to_string())
print("\nRaw reject % by operator (misleading):"); print(rate("operator").round(2))
