#!/usr/bin/env python
"""Figure 4, step 2: retrain with the added compounds.

Usage: python -I scripts/series_train.py <results_dir>/series <results_dir>/training_pool.parquet [--shard i/k] [--device auto]
One run = (bin, size, seed) of runs.csv (identical purchases are run once) plus one baseline per seed (bin "none").
Training set: the pre-2023 pool (same 90/10 split per seed as run_multitask.py at full size) plus the added compounds of
ALL series for that run, same 13 outputs; everything else as run_multitask.py.
Writes <series_dir>/preds/<bin>__<size>__s<seed>.npy (predictions for the test compounds: rows of compounds.parquet with
role == "test", in order; columns = the 13 endpoints) and train_log_shard*.csv.
63 runs of about 10 minutes each with 4 workers on one GPU (set OMP_NUM_THREADS=2 per worker):
  for i in 0 1 2 3; do OMP_NUM_THREADS=2 python -I scripts/series_train.py rerun/series rerun/training_pool.parquet --shard /4 & done"""
import argparse, math, os, sys, time, warnings, logging
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
ap=argparse.ArgumentParser(); ap.add_argument("d"); ap.add_argument("pool"); ap.add_argument("--shard",default="0/1"); ap.add_argument("--device",default="auto")
ap.add_argument("--epochs",type=int,default=0); ap.add_argument("--limit",type=int,default=0)
args=ap.parse_args(); D=args.d; SH,NSH=map(int,args.shard.split("/"))
EP=["logd","ksol","hlm_clint","mlm_clint","rlm_clint","caco2_papp_ab","caco2_efflux","mdr1_mdck_papp_ab","mppb_fu","cyp1a2_pic50","cyp2c9_pic50","cyp2d6_pic50","cyp3a4_pic50"]
VAL_FRAC,BATCH,BASE_EPOCHS,MIN_STEPS,MAX_EPOCHS=0.1,64,50,2000,500
pool=pd.read_parquet(args.pool); comp=pd.read_parquet(D+"/compounds.parquet"); pur=pd.read_parquet(D+"/purchases.parquet"); runs=pd.read_csv(D+"/runs.csv")
runs=runs[runs["size"]==runs.dup_of_size]
todo=[("none",0,s) for s in range(3)]+sorted(zip(runs.bin,runs["size"],runs.seed),key=lambda r:(r[2],r[1] or 10**9,r[0]))
PRED="preds"
os.makedirs(f"{D}/{PRED}",exist_ok=True)
todo=[r for i,r in enumerate(todo) if i%NSH==SH and not os.path.exists(f"{D}/{PRED}/{r[0]}__{r[1]}__s{r[2]}.npy")]
N,YA=len(pool),pool[EP].to_numpy(float); test=comp[comp.role=="test"]
import torch
from lightning import pytorch as pl
from chemprop import data, featurizers, models, nn
for n in ("lightning.pytorch","lightning","lightning.fabric","chemprop"): logging.getLogger(n).setLevel(logging.ERROR)
DEVICE=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
FEAT=featurizers.SimpleMoleculeMolGraphFeaturizer()
class KeepBest(pl.Callback):
    def __init__(self): self.best,self.epoch,self.state=math.inf,-1,None
    def on_validation_epoch_end(self,trainer,module):
        v=trainer.callback_metrics.get("val_loss")
        if v is not None and float(v)<self.best:
            self.best,self.epoch=float(v),trainer.current_epoch
            self.state={k:t.detach().cpu().clone() for k,t in module.state_dict().items()}
def dataset(smiles,y=None):
    return data.MoleculeDataset([data.MoleculeDatapoint.from_smi(s,None if y is None else r) for s,r in zip(smiles,y if y is not None else [None]*len(smiles))],FEAT)
test_loader=data.build_dataloader(dataset(test.smiles_std),batch_size=256,num_workers=0,shuffle=False)
print(f"{len(todo)} runs to do on {DEVICE}",flush=True)
log=f"{D}/train_log_shard{SH}of{NSH}.csv"
for bn,size,seed in todo:
    t0=time.time(); pl.seed_everything(seed,workers=True,verbose=False)
    perm=np.random.RandomState(1000+seed).permutation(N); n_val=max(int(round(VAL_FRAC*N)),20); va,tr=perm[:n_val],perm[n_val:]
    if args.limit: tr=tr[:args.limit]
    idx=np.unique(pur.loc[(pur.bin==bn)&(pur["size"]==size)&(pur.seed==seed),"idx"].values) if bn!="none" else np.array([],int)
    add=comp.loc[idx]; assert (add.role=="cand").all()
    y_tr=np.vstack([YA[tr],add[EP].to_numpy(float)])
    dtr=dataset(list(pool.smiles_std.iloc[tr])+list(add.smiles_std),y_tr); dva=dataset(pool.smiles_std.iloc[va],YA[va])
    scaler=dtr.normalize_targets(); dva.normalize_targets(scaler); dtr.cache=dva.cache=True
    ltr=data.build_dataloader(dtr,batch_size=BATCH,num_workers=0,seed=seed); lva=data.build_dataloader(dva,batch_size=256,num_workers=0,shuffle=False)
    model=models.MPNN(nn.BondMessagePassing(),nn.NormAggregation(),nn.RegressionFFN(n_tasks=len(EP),output_transform=nn.UnscaleTransform.from_standard_scaler(scaler)))
    keep=KeepBest(); epochs=args.epochs or int(min(max(BASE_EPOCHS,math.ceil(MIN_STEPS/math.ceil(len(dtr)/BATCH))),MAX_EPOCHS))
    trainer=pl.Trainer(accelerator={"cuda":"gpu"}.get(DEVICE,DEVICE),devices=1,max_epochs=epochs,callbacks=[keep],logger=False,enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,num_sanity_val_steps=0)
    trainer.fit(model,ltr,lva)
    if keep.state is not None: model.load_state_dict(keep.state)
    pred=torch.cat(trainer.predict(model,test_loader)).float().cpu().numpy().reshape(len(test),len(EP))
    secs=time.time()-t0
    if not args.epochs and not args.limit: np.save(f"{D}/{PRED}/{bn}__{size}__s{seed}.npy",pred)
    pd.DataFrame([dict(bin=bn,size=size,seed=seed,n_added=len(add),n_train=len(dtr),epochs=epochs,best_epoch=keep.epoch+1,val_loss=keep.best,seconds=round(secs,1))]).to_csv(log,mode="a",header=not os.path.exists(log),index=False)
    print(f"{bn} size={size} s={seed} added {len(add)} {secs:7.1f}s ep {keep.epoch+1}/{epochs} val {keep.best:.4f}",flush=True)
print("shard finished",flush=True); sys.stdout.flush(); os._exit(0)
