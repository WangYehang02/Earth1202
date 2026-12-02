"""TRAIN policy calibration and label-free local residual posterior decoding."""
import numpy as np
from posterior_method import decode
GRID=(0.,.02,.05,.1,.2,.4,None)
def counts(y,negative,p):
    known=np.isfinite(y);issued=np.isfinite(p);correct=known&issued&(abs(p-y)<=.1000001)
    return np.stack((correct,(known|negative)&issued&~correct,known&~correct),-1).sum(0)
def f1(c):
    den=2*c[:,0]+c[:,1]+c[:,2]
    return np.divide(2*c[:,0],den,out=np.full(2,np.nan),where=den>0)
def select(fields,y,negative,policy_rows):
    rows=np.flatnonzero(policy_rows);a={k:v[rows] for k,v in fields.items()};old=a['baseline'];base=counts(y[rows],negative[rows],old);prior=np.nan_to_num(f1(base),nan=.5);best=dict(parent_F1=prior.tolist(),gamma=[None,None],keep_finite=True);bestkey=(float(np.nanmean(f1(base))),0);feasible=0
    for gp in GRID:
        for gs in GRID:
            pred=decode(a,prior,(gp,gs),True);c=counts(y[rows],negative[rows],pred)
            if np.any(c[:,0]<base[:,0]) or np.any(np.isfinite(f1(base))&(f1(c)+1e-12<f1(base))):continue
            if (np.isfinite(y[rows])&(abs(old-y[rows])<=.5000001)&(abs(pred-y[rows])>30)).any():continue
            same=(~np.isfinite(old)&~np.isfinite(pred))|(np.isfinite(old)&np.isfinite(pred)&(abs(old-pred)<=1e-5));key=(float(np.nanmean(f1(c))),-int((~same).sum()));feasible+=1
            if key>bestkey:bestkey=key;best=dict(parent_F1=prior.tolist(),gamma=[gp,gs],keep_finite=True)
    return dict(best,policy_rows=len(rows),feasible_grid_points=feasible,baseline_counts=base.tolist(),objective=bestkey[0])
