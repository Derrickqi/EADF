from pathlib import Path
import argparse, zipfile, io
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

def verify(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        p=pd.read_csv(z.open("predictions.csv"), dtype={"id":str})
        ref=pd.read_csv(z.open("per_seed.csv"))
    keys=[c for c in ref.columns if c in p.columns and c not in ["n","accuracy","majority_agreement","pooled_f1","group_weighted_f1","mean_group_f1","majority_pooled_f1"]]
    out=[]
    for k,g in p.groupby(keys,dropna=False):
        labels=sorted(g.label.unique())
        w=1/g.groupby("group")["group"].transform("size")
        out.append(dict(zip(keys,k),pooled_recomputed=f1_score(g.label,g.prediction,labels=labels,average="macro",zero_division=0),weighted_recomputed=f1_score(g.label,g.prediction,labels=labels,average="macro",sample_weight=w,zero_division=0)))
    a=ref.merge(pd.DataFrame(out),on=keys,validate="one_to_one")
    assert len(a)==len(ref)==len(out)
    e1=(a.pooled_f1-a.pooled_recomputed).abs().max();e2=(a.group_weighted_f1-a.weighted_recomputed).abs().max()
    print(path.name,len(p),len(a),e1,e2)
    assert max(e1,e2)<1e-10
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("directory",type=Path);args=ap.parse_args()
    for s in ["9_1","9_2","9_3"]:verify(args.directory/f"stage{s}_results.zip")
