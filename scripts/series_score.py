#!/usr/bin/env python
"""Figure 4, step 3: score every run inside each series.

Usage: python -I scripts/series_score.py <results_dir>/series
Reads compounds.parquet, purchases.parquet, maxsim.npz and preds/*.npy; writes cells.csv, one row per run, series and
endpoint (15+ measured test compounds):
  rho          Spearman between prediction and measurement inside the series' test half
  base, gain   the same seed's baseline (nothing added) and rho - base
  low          True if the baselines of the OTHER two seeds average below 0.5 (so picking weak pairs does not bias the gain)
  n_own        added compounds of this series measured on the endpoint
  add_<bin>    added compounds of the run (from any series) measured on the endpoint, by their similarity to THIS series"""
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = sys.argv[1]
EP = ["logd", "ksol", "hlm_clint", "mlm_clint", "rlm_clint", "caco2_papp_ab", "caco2_efflux", "mdr1_mdck_papp_ab", "mppb_fu",
      "cyp1a2_pic50", "cyp2c9_pic50", "cyp2d6_pic50", "cyp3a4_pic50"]
EDGES, BINS = [0, .3, .5, .7, 1.01], ["lt0.3", "0.3-0.5", "0.5-0.7", "ge0.7"]
comp, pur, z = pd.read_parquet(D + "/compounds.parquet"), pd.read_parquet(D + "/purchases.parquet"), np.load(D + "/maxsim.npz")
cand = z["cand"]
pos = np.full(len(comp), -1)
pos[cand] = np.arange(len(cand))
test = comp[comp.role == "test"].reset_index(drop=True)
Y, L = test[EP].to_numpy(float), comp[EP].notna().to_numpy()
cells = [(sid, j, np.where((test.sid == sid).values & ~np.isnan(Y[:, j]))[0]) for sid in sorted(test.sid.unique()) for j in range(len(EP))]
cells = [c for c in cells if len(c[2]) >= 15]
binof = {sid: np.digitize(z[sid.replace(":", "__")], EDGES) - 1 for sid in test.sid.unique()}
rows = []
for f in sorted(glob.glob(D + "/preds/*.npy")):
    bn, size, seed = os.path.basename(f)[:-4].split("__")
    size, seed, pred = int(size), int(seed[1:]), np.load(f)
    sel = pur[(pur.bin == bn) & (pur["size"] == size) & (pur.seed == seed)] if bn != "none" else pur.iloc[:0]
    idx, own = np.unique(sel.idx.values).astype(int), sel.groupby("sid").idx.apply(set).to_dict()
    for sid, j, r in cells:
        b, lab = binof[sid][pos[idx]], L[idx, j]
        d = dict(bin=bn, size=size, seed=seed, sid=sid, source=sid.split(":")[0], endpoint=EP[j], n_test=len(r),
                 rho=spearmanr(Y[r, j], pred[r, j])[0], n_own=int(sum(L[i, j] for i in own.get(sid, ()))))
        for k, nm in enumerate(BINS):
            d["add_" + nm] = int((lab & (b == k)).sum())
        rows.append(d)
c = pd.DataFrame(rows)
base = c[c.bin == "none"].pivot_table(index=["sid", "endpoint"], columns="seed", values="rho")
c["base"] = [base.loc[(s, e), sd] for s, e, sd in zip(c.sid, c.endpoint, c.seed)]
oth = pd.concat({sd: base.drop(columns=sd).mean(axis=1) for sd in base.columns}, names=["seed"]).rename("base_other").reset_index()
c = c.merge(oth, on=["seed", "sid", "endpoint"], how="left")
c["low"], c["gain"] = c.base_other < 0.5, c.rho - c.base
c.to_csv(D + "/cells.csv", index=False)
b = c[c.bin == "none"]
print(f"{b.groupby(['sid', 'endpoint']).ngroups} series-endpoint pairs in {b.sid.nunique()} series; baseline mean {b.rho.mean():.3f}; "
      f"{b.low.mean():.0%} start below 0.5 (mean {b[b.low].rho.mean():.3f})")
