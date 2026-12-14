#!/usr/bin/env python
"""Figure 4, step 1: series, test halves and the compounds to add.

Usage: python -I scripts/series_prepare.py <processed_dir> <results_dir>
  reads  <processed_dir>/test/test_all.parquet (OpenADMET test sets) and <results_dir>/heldout_compounds.parquet
  writes <results_dir>/series/compounds.parquet, maxsim.npz, purchases.parquet, runs.csv

Series: inside each test source except the random ChEMBL hold-out, compounds are clustered by structure (Butina, Morgan
fingerprints radius 2 / 2048 bits, Tanimoto distance 0.7); clusters of 50+ compounds are the series. A random half of each
series is its test set. Every other held-out compound (any source) can be added to training.
Each addable compound is given to the ONE series whose test compounds it is most similar to, and binned by that
similarity (below 0.3, 0.3-0.5, 0.5-0.7, 0.7 and above); it counts for a series only if it is measured on an endpoint the
series is scored on (15+ measured test compounds). A run is (bin, size, seed): every series gets its first `size`
compounds of that bin in a seeded random order (size 0 = all). Because a compound belongs to its most similar series, a
run for one bin shows no series anything from a higher bin."""
import sys
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")
P, R = sys.argv[1], sys.argv[2]
O = R + "/series"
import os
os.makedirs(O, exist_ok=True)
EP = ["logd", "ksol", "hlm_clint", "mlm_clint", "rlm_clint", "caco2_papp_ab", "caco2_efflux", "mdr1_mdck_papp_ab", "mppb_fu",
      "cyp1a2_pic50", "cyp2c9_pic50", "cyp2d6_pic50", "cyp3a4_pic50"]
EDGES, BINS, SIZES = [0, .3, .5, .7, 1.01], ["lt0.3", "0.3-0.5", "0.5-0.7", "ge0.7"], [10, 30, 100, 300, 10**9]
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

# all held-out compounds, one row per source and compound, one column per endpoint
h = pd.read_parquet(R + "/heldout_compounds.parquet").rename(columns={"held_set": "dataset"})
t = pd.read_parquet(P + "/test/test_all.parquet")
t = t[t.usable & (t.relation == "=")]
w = (t.pivot_table(index=["test_set", "inchikey", "smiles_std"], columns="endpoint", values="y", aggfunc="mean")
     .reset_index().rename(columns={"test_set": "dataset"}))
a = pd.concat([h[["dataset", "inchikey", "smiles_std"] + EP], w], ignore_index=True)

# series: Butina clusters inside each source
ser = []
for ds, d in a[a.dataset != "chembl_random"].groupby("dataset"):
    d = d.reset_index(drop=True)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smiles_std]
    dist = []
    for i in range(1, len(fps)):
        dist.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    lab = np.zeros(len(fps), int)
    for k, c in enumerate(Butina.ClusterData(dist, len(fps), 0.7, isDistData=True)):
        lab[list(c)] = k
    ser.append(d[["dataset", "inchikey"]].assign(series=lab))
a = a.merge(pd.concat(ser), on=["dataset", "inchikey"], how="left")
sz = a.groupby(["dataset", "series"]).size()
big = sz[sz >= 50].index
a["sid"] = [f"{d}:{int(s)}" if (d, s) in big else None for d, s in zip(a.dataset, a.series.fillna(-1))]

# a random half of each series is its test set
rng = np.random.RandomState(0)
a["role"] = "cand"
for sid, g in a[a.sid.notna()].groupby("sid"):
    idx = rng.permutation(g.index.values)
    a.loc[idx[:len(idx) // 2], "role"] = "test"

# highest similarity of every addable compound to each series' test compounds
fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in a.smiles_std]
cand = a.index[a.role == "cand"].values
cf = [fps[i] for i in cand]
M = {}
for sid, g in a[a.role == "test"].groupby("sid"):
    mx = np.zeros(len(cand))
    for i in g.index:
        mx = np.maximum(mx, DataStructs.BulkTanimotoSimilarity(fps[i], cf))
    M[sid] = mx.astype(np.float32)
np.savez_compressed(O + "/maxsim.npz", cand=cand, **{k.replace(":", "__"): v for k, v in M.items()})

# each addable compound belongs to its most similar series; purchases per bin, size and seed
tst = a[a.role == "test"]
sids = [s for s, g in tst.groupby("sid") if (g[EP].notna().sum() >= 15).any()]
MM = np.vstack([M[s] for s in sids])
near, gb = MM.argmax(0), np.digitize(MM.max(0), EDGES) - 1
L = a.loc[cand, EP].notna().values
rows = []
for i, sid in enumerate(sids):
    g = tst[tst.sid == sid]
    eps = [j for j, e in enumerate(EP) if g[e].notna().sum() >= 15]
    for k, bn in enumerate(BINS):
        el = cand[(near == i) & (gb == k) & L[:, eps].any(1)]
        for seed in range(3):
            o = np.random.RandomState([seed, k, i]).permutation(el)
            for s in SIZES:
                rows.append(pd.DataFrame(dict(bin=bn, size=0 if s > 10**8 else s, seed=seed, sid=sid, idx=o[:s])))
p = pd.concat(rows, ignore_index=True)
runs = p.groupby(["bin", "size", "seed"]).idx.agg(lambda x: hash(tuple(sorted(set(x))))).rename("h").reset_index()
runs["n_added"] = p.groupby(["bin", "size", "seed"]).idx.nunique().values
runs["dup_of_size"] = runs.groupby(["bin", "seed", "h"])["size"].transform(lambda x: sorted(x, key=lambda v: v or 10**9)[0])
a.to_parquet(O + "/compounds.parquet")
p.to_parquet(O + "/purchases.parquet")
runs.drop(columns="h").to_csv(O + "/runs.csv", index=False)
print(f"{len(sids)} series scored, {int((a.role == 'test').sum())} test compounds, {len(cand)} addable, "
      f"{int((runs['size'] == runs.dup_of_size).sum())} training runs + 3 baselines")
