import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import argparse, zipfile, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
M=['macro_f1','balanced_accuracy','adjusted_ba','mcc','kappa','accuracy']
def rng(*args): return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:8],'little'))
def div(a,b): return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def metrics(c):
 c=np.asarray(c,dtype=float); t=c.sum(-1); p=c.sum(-2); n=t.sum(-1); d=np.diagonal(c,axis1=-2,axis2=-1); k=c.shape[-1]; h=d.sum(-1); dot=(t*p).sum(-1)
 ba=div(d,t).mean(-1)
 return np.stack([div(2*d,t+p).mean(-1),ba,(ba-1/k)/(1-1/k),div(h*n-dot,np.sqrt(np.maximum(0,(n*n-(p*p).sum(-1))*(n*n-(t*t).sum(-1))))),div(h*n-dot,n*n-dot),div(h,n)],-1)
def dummy(r,t,q,R): return np.stack([r.multinomial(int(n),q,size=R) for n in t],1)
def perm(r,t,p,R):
 rem=np.tile(p,(R,1)); out=np.zeros((R,len(t),len(t)),int)
 for i,n in enumerate(t[:-1]):
  left=np.full(R,n); total=rem.sum(1)
  for j in range(len(t)-1):
   good=rem[:,j]; valid=(left>0)&(total>0); draw=np.zeros(R,int); draw[valid]=r.hypergeometric(good[valid],(total-good)[valid],left[valid]); out[:,i,j]=draw; left-=draw; total-=good
  out[:,i,-1]=left; rem-=out[:,i]
 out[:,-1]=rem; return out

def load(path,tag,full):
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  s=pd.read_csv(z.open('splits.csv'),dtype={'id':str})
  parts=[]
  for d in pd.read_csv(z.open('predictions.csv'),dtype={'id':str,'label':str,'prediction':str,'majority':str},chunksize=200000):
   if tag=='twitter':
    if not full: d=d[d.method.isin(['group_LEACE','original'])]
   else:
    d=d[(d.cache=='fresh_fp32')&(d.input_dtype=='float64')].rename(columns={'event':'group'}).assign(population='PHEME',encoder='roberta',target='veracity',init=42)
    if not full: d=d[d.method.isin(['B0_original','B3_LEACE'])]
   parts.append(d[['population','protocol','seed','fold','encoder','method','target','readout','init','id','group','label','prediction','majority']])
  if tag=='pheme': s=s.assign(population='PHEME')
 return pd.concat(parts,ignore_index=True),s

def analyze(d,s,R,B,seed,out,tag):
 keys=['population','protocol','target','encoder','method','readout']; sk=['population','protocol','seed','fold']; meta=d[['population','target','id','group','label']].drop_duplicates(); assert not meta.duplicated(['population','target','id']).any()
 maps={(p,t):x.set_index('id').label.to_dict() for (p,t),x in meta.groupby(['population','target'])}; tr={k:x.id.tolist() for k,x in s[s.role=='train'].groupby(sk)}; te={k:set(x.id) for k,x in s[s.role=='test'].groupby(sk)}
 rows=[]; nulls=[]; boots=[]; conf=[]; detail=[]
 for key,x in d.groupby(keys,sort=True):
  p,pro,target,enc,method,readout=key; info=dict(zip(keys,key)); lm={a:i for i,a in enumerate(sorted(set(maps[p,target].values())))}; labs=list(lm); k=len(labs); groups=sorted(x.group.unique()); gm={a:i for i,a in enumerate(groups)}; ng=len(groups)
  W=rng(seed,p,pro,target,'bootstrap').multinomial(ng,np.ones(ng)/ng,size=B).astype(float); valid=np.ones(B,bool); bm=np.zeros((B,len(M))); bn=bm.copy(); obs=[]; maj=[]; gw=[]; ns={n:[] for n in ['uniform','stratified','prediction_permutation','group_label_permutation']}
  for (sd,ini),a in x.groupby(['seed','init']):
   assert not a.id.duplicated().any(),(key,sd,ini)
   A=np.zeros((ng,k,k)); E=A.copy(); J=np.zeros((k,k)); U=np.zeros((R,k,k)); S=U.copy(); P=U.copy(); G=U.copy(); group_ok=pro=='group_separated' and target=='veracity'
   for f,b in a.groupby('fold'):
    kk=(p,pro,sd,f); assert set(b.id)==te[kk],(key,sd,f); assert not set(tr[kk])&set(b.id)
    y=b.label.map(lm).to_numpy(); pred=b.prediction.map(lm).to_numpy(); g=b.group.map(gm).to_numpy(); t=np.bincount(y,minlength=k); pn=np.bincount(pred,minlength=k); counts=np.bincount([lm[maps[p,target][j]] for j in tr[kk]],minlength=k); q=counts/counts.sum()
    assert np.all(counts>0); assert (b.majority.map(lm).to_numpy()==np.argmax(counts)).all(),(key,sd,f,'majority')
    np.add.at(A,(g,y,pred),1); np.add.at(E,(g,y),np.broadcast_to(q,(len(y),k))); np.add.at(J,(y,b.majority.map(lm).to_numpy()),1)
    r=rng(seed,p,pro,target,sd,f); U+=dummy(r,t,np.ones(k)/k,R); S+=dummy(r,t,q,R); P+=perm(rng(seed,key,sd,ini,f),t,pn,R)
    if group_ok:
     ug,inv=np.unique(g,return_inverse=True); h=np.zeros((len(ug),k)); np.add.at(h,(inv,pred),1); yy=np.array([y[inv==j][0] for j in range(len(ug))]); group_ok=all(np.unique(y[inv==j]).size==1 for j in range(len(ug)))
     if group_ok:
      sh=np.argsort(rng(seed,p,pro,sd,f,'group').random((R,len(ug))),axis=1); G+=np.einsum('rgk,gj->rkj',np.eye(k)[yy[sh]],h,optimize=True)
   c=A.sum(0); assert (c.sum(1)>0).all(); o=metrics(c); obs.append(o); maj.append(metrics(J)); sizes=A.sum((1,2)); gw.append(metrics((A/np.maximum(sizes,1)[:,None,None]).sum(0))[0]); detail.append(dict(info,seed=sd,init=ini,**dict(zip(M,o))))
   for name,arr in [('uniform',U),('stratified',S),('prediction_permutation',P)]: ns[name].append(metrics(arr))
   if group_ok: ns['group_label_permutation'].append(metrics(G))
   ac=(W@A.reshape(ng,-1)).reshape(B,k,k); ec=(W@E.reshape(ng,-1)).reshape(B,k,k); valid &= (ac.sum(-1)>0).all(-1); bm+=metrics(ac); bn+=metrics(ec)
   for j,l in enumerate(labs):
    for h,pl in enumerate(labs): conf.append(dict(info,seed=sd,init=ini,true_label=l,predicted_label=pl,count=int(c[j,h])))
  o=np.mean(obs,axis=0); n=len(obs); rows.append(dict(info,n_groups=ng,n_repeats=n,group_weighted_f1=np.mean(gw),majority_f1=np.mean(maj,axis=0)[0],**dict(zip(M,o))))
  for name,arr in ns.items():
   if not arr: continue
   v=np.mean(arr,axis=0)
   for j,m in enumerate(M): nulls.append(dict(info,baseline=name,metric=m,observed=o[j],null_mean=v[:,j].mean(),null_q025=np.quantile(v[:,j],.025),null_q975=np.quantile(v[:,j],.975),delta=o[j]-v[:,j].mean(),replicates=R))
  dif=(bm-bn)[valid]/n
  for j,m in enumerate(M): boots.append(dict(info,metric=m,bootstrap_mean=dif[:,j].mean(),ci_low=np.quantile(dif[:,j],.025),ci_high=np.quantile(dif[:,j],.975),valid_replicates=len(dif),requested=B,reference='train-prior expected confusion; fixed OOF predictions'))
  print(tag,key,round(o[0],4),flush=True)
 for name,ls in [('observed',rows),('chance',nulls),('bootstrap',boots),('confusion',conf),('per_seed_init',detail)]: pd.DataFrame(ls).to_csv(out/f'{tag}_{name}.csv',index=False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--twitter',required=True);p.add_argument('--pheme',required=True);p.add_argument('--out',required=True);p.add_argument('--repeats',type=int,default=1000);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=9901);p.add_argument('--full',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 for tag,path in [('twitter',a.twitter),('pheme',a.pheme)]:
  d,s=load(path,tag,a.full); analyze(d,s,a.repeats,a.bootstrap,a.seed,out,tag);del d,s
 (out/'manifest.json').write_text(json.dumps(vars(a),indent=2));print('COMPLETE',out,flush=True)
if __name__=='__main__': main()
