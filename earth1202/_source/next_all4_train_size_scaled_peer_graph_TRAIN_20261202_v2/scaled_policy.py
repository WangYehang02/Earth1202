"""Choose a later checkpoint against a frozen source-free H KEEP parent."""
from pathlib import Path
import sys,numpy as np
H=Path(__file__).resolve().parent.parent/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1'
sys.path.insert(0,str(H))
from graph_method import GRID,fields,decode,counts,f1

def predict(scores,time,valid,parent,config):
    if config['identity']:return parent.copy()
    return decode(fields(scores[config['selected_step']],time,valid,parent),config['parent_F1'],config['gamma'],True)

def choose(scores,time,valid,parent,native,y,negative,policy):
    row=np.flatnonzero(policy);old=parent[row];base=counts(y[row],negative[row],old);prior=np.nan_to_num(f1(base),nan=.5)
    best=dict(identity=True,selected_step=2000,gamma=[None,None],parent_F1=prior.tolist())
    key=(float(np.nanmean(f1(base))),0,-2000);feasible=0
    for step in sorted(scores):
        if step<=2000:continue
        f=fields(scores[step][row],time[row],valid[row],old)
        for gp in GRID:
            for gs in GRID:
                p=decode(f,prior,(gp,gs),True);c=counts(y[row],negative[row],p)
                if (c[:,0]<base[:,0]).any() or (np.isfinite(f1(base))&(f1(c)+1e-12<f1(base))).any():continue
                if any((np.isfinite(y[row])&(abs(reference-y[row])<=.5000001)&(abs(p-y[row])>30)).any() for reference in (old,native[row])):continue
                same=(~np.isfinite(old)&~np.isfinite(p))|(np.isfinite(old)&np.isfinite(p)&(abs(old-p)<=1e-5));candidate=(float(np.nanmean(f1(c))),-int((~same).sum()),-step);feasible+=1
                if candidate>key:key=candidate;best=dict(identity=False,selected_step=step,gamma=[gp,gs],parent_F1=prior.tolist())
    return dict(best,policy_rows=len(row),feasible_grid_points=feasible,parent_counts=base.tolist(),objective=key[0],new_threshold_triplet_selections=1)
