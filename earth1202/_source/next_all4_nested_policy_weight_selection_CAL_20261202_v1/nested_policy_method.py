"""Same offline policy rule for every library; chooses one complete P/S weight family."""
import numpy as np
ORDER=('M239','G_small239','G_broader239','Q239')
EPS=.1000001
def counts(y,negative,pred):
 known=np.isfinite(y);issued=np.isfinite(pred);ok=known&issued&(abs(pred-y)<=EPS)
 return np.stack((ok,(known|negative)&issued&~ok,known&~ok),-1).sum(0)
def f1(c):
 den=2*c[:,0]+c[:,1]+c[:,2]
 return np.divide(2*c[:,0],den,out=np.full(2,np.nan),where=den>0)
def choose(y,negative,predictions,parent_B,native,policy):
 """Only the explicitly selected inner-policy rows influence this categorical choice."""
 ii=np.flatnonzero(policy);assert len(ii)>0
 truth=y[ii];negative=negative[ii];pred={name:np.asarray(predictions[name])[ii] for name in ORDER}
 old=pred['M239'];references=(old,parent_B[ii],native[ii]);base=counts(truth,negative,old);base_f=f1(base);assert np.isfinite(base_f).all()
 selected='M239';best=(float(base_f.mean()),0,0);audits={}
 for index,name in enumerate(ORDER):
  point=pred[name];c=counts(truth,negative,point);ff=f1(c);severe=np.zeros(truth.shape,bool)
  for prior in references:severe|=np.isfinite(truth)&(abs(prior-truth)<=.5000001)&(abs(point-truth)>30)
  finite_kept=not(np.isfinite(parent_B[ii])&~np.isfinite(point)).any()
  eligible=bool(finite_kept and (c[:,0]>=base[:,0]).all() and (ff+1e-12>=base_f).all() and not severe.any())
  same=(~np.isfinite(old)&~np.isfinite(point))|(np.isfinite(old)&np.isfinite(point)&(abs(old-point)<=1e-5));edits=int((~same).sum());key=(float(ff.mean()),-edits,-index)
  if name=='M239':assert eligible
  if eligible:
   better=key[0]>best[0]+1e-12 or (abs(key[0]-best[0])<=1e-12 and key[1:]>best[1:])
   if better:selected=name;best=key
  audits[name]=dict(eligible=eligible,counts=c.tolist(),F1_percent=(ff*100).tolist(),mean_F1_percent=key[0]*100,edits_vs_M=edits,new_severe=int(severe.sum()),finite_B_retained=finite_kept)
 return dict(selected_family=selected,policy_rows=len(ii),audit=audits,objective_percent=best[0]*100)
def majority(choices):
 assert len(choices)==3 and all(v in ORDER for v in choices)
 return max(ORDER,key=lambda name:(choices.count(name),-ORDER.index(name)))
