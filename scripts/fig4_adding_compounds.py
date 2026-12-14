#!/usr/bin/env python
"""Figure 4: ranking inside a series against the number of measured compounds added, by their similarity to the series.

Usage: python -I scripts/fig4_adding_compounds.py <results_dir>
Reads <results_dir>/series/cells.csv (series_score.py); writes fig4_adding_compounds.png and .csv into <results_dir>.
Shown: series-endpoint pairs that rank below 0.5 before anything is added (judged on the other two seeds' baselines).
x: added compounds in the tested similarity range that are measured on the endpoint (from any series' additions).
y: Spearman inside the series' test half, averaged per pair first, then over pairs; band = standard error over pairs;
points with fewer than 10 pairs are left out. "none" = the model trained on the pre-2023 pool only."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
c = pd.read_csv(R + "/series/cells.csv")
r = c[(c.bin != "none") & c.low].copy()
r["n"] = [row["add_" + row["bin"]] for _, row in r.iterrows()]
EDG, LAB = [0.5, 4.5, 9.5, 19.5, 39.5, 79.5, 1e6], ["1–4", "5–9", "10–19", "20–39", "40–79", "80+"]
r["b"] = np.digitize(r.n, EDG) - 1
r = r[r.b >= 0]
BINS = [("ge0.7", "0.7 or higher (close analogues)", "#0e3d7e"), ("0.5-0.7", "0.5 to 0.7", "#1b64be"),
        ("0.3-0.5", "0.3 to 0.5", "#338ced"), ("lt0.3", "below 0.3 (unrelated chemistry)", "#84b9f3")]
base = c[(c.bin == "none") & c.low].rho.mean()
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=200)
ax.axhline(0.5, color="#666666", lw=1, ls=(0, (4, 3)))
ax.text(-0.45, 0.507, "target: 0.5", color="#666666", fontsize=10, va="bottom")
ends, out = [], [dict(similarity="any", added="none", spearman=base, sem=np.nan, pairs=int(c[(c.bin == "none") & c.low].groupby(["sid", "endpoint"]).ngroups))]
for key, lab, col in BINS:
    g = r[r.bin == key]
    cell = g.groupby(["b", "sid", "endpoint"]).rho.mean().reset_index()
    t = cell.groupby("b").rho.agg(["mean", "sem", "size"])
    t = t[t["size"] >= 10]
    x, y = np.r_[-0.6, t.index.values], np.r_[base, t["mean"].values]
    ax.plot(x, y, color=col, lw=2, marker="o", ms=6.5, mec="white", mew=1.5, zorder=3)
    ax.fill_between(t.index.values, t["mean"] - t["sem"], t["mean"] + t["sem"], color=col, alpha=0.12, lw=0)
    ends.append([y[-1], lab, col])
    out += [dict(similarity=key, added=LAB[i], spearman=row["mean"], sem=row["sem"], pairs=int(row["size"])) for i, row in t.iterrows()]
ends.sort()
for i in range(1, len(ends)):                      # keep the end labels apart
    if ends[i][0] - ends[i - 1][0] < 0.032:
        ends[i][0] = ends[i - 1][0] + 0.032
for y, lab, col in ends:
    ax.plot([5.12], [y], marker="s", ms=7, color=col, clip_on=False)
    ax.text(5.25, y, lab, va="center", color="#191919", fontsize=10.5, clip_on=False)
ax.text(5.05, ends[-1][0] + 0.055, "Similarity of the added compounds\nto the series", color="#666666", fontsize=10, va="bottom", clip_on=False)
ax.set_xticks([-0.6] + list(range(6)))
ax.set_xticklabels(["none"] + LAB)
ax.set_xlim(-0.9, 5.05)
ax.set_ylim(0.2, 0.75)
ax.set_xlabel("Measured compounds added to the training data, per series")
ax.set_ylabel("Ranking accuracy inside the series (Spearman)")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#bbbbbb")
fig.subplots_adjust(right=0.70, left=0.09, top=0.95, bottom=0.12)
fig.savefig(R + "/fig4_adding_compounds.png")
pd.DataFrame(out).round(4).to_csv(R + "/fig4_adding_compounds.csv", index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))
