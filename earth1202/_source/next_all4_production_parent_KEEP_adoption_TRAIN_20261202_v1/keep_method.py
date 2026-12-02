"""Observation-only action features and the common KEEP/adopt decoder."""
import hashlib
import numpy as np
EPS=.1000001
ARMS=('contextual_keep_correctness','mass_only_keep_correctness')

def closure_hash(ds,unit,purpose):
    return int(hashlib.sha256(f'20261202|{ds}|{unit}|{purpose}'.encode()).hexdigest()[:16],16)

def features(packet):
    native=np.asarray(packet['native_P_S'])[:,1].astype(float);t=np.asarray(packet['times'],float);f=np.asarray(packet['features'],np.float32);valid=np.asarray(packet['candidate_valid'],bool)
    n=len(t);diff=np.where(np.isfinite(t)&np.isfinite(native[:,:,None]),abs(t-native[:,:,None]),np.inf);index=diff.argmin(-1);index[~np.isfinite(native)]=18
    chosen=np.take_along_axis(diff,index[:,:,None],axis=2)[:,:,0]
    assert np.all((chosen<=1e-4)|~np.isfinite(native)),'Finite native baseline missing from its frozen candidate bank'
    keep=np.take_along_axis(f,index[:,:,None,None],axis=2)[:,:,0];a=np.concatenate((native[:,:,None],t),2);af=np.concatenate((keep[:,:,None],f),2);finite=np.concatenate((np.isfinite(native)[:,:,None],valid&np.isfinite(t)),2)
    duration=np.asarray(packet['duration'],float)[:,None,None];delta=np.where(np.isfinite(a)&np.isfinite(native[:,:,None]),a-native[:,:,None],0.);signed=np.sign(delta)*np.log1p(abs(delta))/5;absolute=np.log1p(abs(delta))/5
    phase=np.broadcast_to(np.eye(2,dtype=np.float32)[None,:,None,:],(n,2,20,2));is_keep=np.broadcast_to((np.arange(20)==0)[None,None,:],(n,2,20));basefinite=np.broadcast_to(np.isfinite(native)[:,:,None],(n,2,20));same=np.isfinite(a)&np.isfinite(native[:,:,None])&(abs(a-native[:,:,None])<=1e-5)
    aux=np.stack((is_keep,signed,absolute,basefinite,same,np.isfinite(a)),axis=-1).astype(np.float32)
    kept=np.broadcast_to(keep[:,:,None,:],af.shape)
    full=np.concatenate((af,kept,af-kept,phase,aux),-1).astype(np.float32)
    mass=np.concatenate((af[:,:,:,25:29],af[:,:,:,33:34],kept[:,:,:,25:26],af[:,:,:,25:26]-kept[:,:,:,25:26],phase,aux),-1).astype(np.float32)
    assert full.shape==(n,2,20,128) and mass.shape==(n,2,20,15) and np.isfinite(full).all() and np.isfinite(mass).all()
    return dict(times=a,finite=finite,baseline=native,contextual_keep_correctness=full,mass_only_keep_correctness=mass)

def training_arrays(d,arm,y,negative,rows):
    rows=np.asarray(rows,int);t=d['times'][rows];known=np.isfinite(y[rows])|negative[rows];ok=d['finite'][rows]&known[:,:,None];target=np.isfinite(y[rows,:,None])&(abs(t-y[rows,:,None])<=EPS)
    count=np.maximum(ok.sum(-1),1);phase_count=np.maximum(known.sum(0),1);balance=known.sum()/2/phase_count
    weight=np.broadcast_to((balance[None,:]/count)[:,:,None],ok.shape)
    return d[arm][rows][ok],target[ok].astype(np.uint8),weight[ok]

def probabilities(model,d,arm):
    ok=d['finite'];p=np.zeros(ok.shape,float);x=d[arm][ok]
    # Assign once: chained boolean indexing would silently write into a copy.
    values=[]
    for start in range(0,len(x),32768):
        v=model.predict_proba(x[start:start+32768])[:,1] if hasattr(model,'predict_proba') else model.probability(x[start:start+32768]);values.append(v)
    p[ok]=np.concatenate(values) if values else np.empty(0)
    return p

def decode(d,p,config,rows=None):
    rows=np.arange(len(d['times'])) if rows is None else np.asarray(rows,int);t=d['times'][rows];old=d['baseline'][rows];finite=d['finite'][rows];prior=np.asarray(config['parent_F1'],float)
    utility=np.where(finite,p[rows]-prior[None,:,None]/2,-np.inf);utility[:,:,19]=0.;utility[:,:,0]=np.where(np.isfinite(old),utility[:,:,0],0.)
    best=utility.argmax(-1);best_gain=np.take_along_axis(utility,best[:,:,None],2)[:,:,0]-utility[:,:,0]
    gamma=np.array([np.inf if x is None else float(x) for x in config['gamma']]);change=best_gain>gamma[None]+1e-12
    pred=np.take_along_axis(t,best[:,:,None],2)[:,:,0];pred=np.where(change,pred,old)
    conflict=np.isfinite(pred).all(1)&(pred[:,0]>=pred[:,1]);pred[conflict]=old[conflict]
    return pred

def counts(y,negative,p):
    known=np.isfinite(y);issued=np.isfinite(p);correct=known&issued&(abs(p-y)<=EPS)
    return np.stack((correct,(known|negative)&issued&~correct,known&~correct),-1).sum(0)

def f1(c):
    den=2*c[:,0]+c[:,1]+c[:,2];return np.divide(2*c[:,0],den,out=np.full(2,np.nan),where=den>0)

def summary(y,negative,p):
    c=counts(y,negative,p);v=f1(c)
    return {name:dict(TP=int(c[ph,0]),FP=int(c[ph,1]),FN=int(c[ph,2]),F1=float(v[ph]) if np.isfinite(v[ph]) else None,known_positive=int(np.isfinite(y[:,ph]).sum()),verified_negative=int(negative[:,ph].sum()),unknown_issued=int((~np.isfinite(y[:,ph])&~negative[:,ph]&np.isfinite(p[:,ph])).sum()),over30=int((np.isfinite(y[:,ph])&np.isfinite(p[:,ph])&(abs(p[:,ph]-y[:,ph])>30)).sum())) for ph,name in enumerate(('P','S'))}

def calibrate(d,p,y,negative,rows,grid):
    rows=np.asarray(rows,int);base=d['baseline'][rows];bc=counts(y[rows],negative[rows],base);prior=np.nan_to_num(f1(bc),nan=.5);initial=dict(parent_F1=prior.tolist(),gamma=[None,None]);best=dict(initial);best_key=(float(np.nanmean(f1(bc))),0);considered=0
    for gp in grid:
        for gs in grid:
            cfg=dict(parent_F1=prior.tolist(),gamma=[gp,gs]);pred=decode(d,p,cfg,rows);c=counts(y[rows],negative[rows],pred);score=f1(c);before=f1(bc)
            if np.any(c[:,0]<bc[:,0]) or np.any(np.isfinite(before)&(score+1e-12<before)):continue
            severe=np.isfinite(y[rows])&(abs(base-y[rows])<=.5000001)&(abs(pred-y[rows])>30)
            if severe.any():continue
            same=(~np.isfinite(pred)&~np.isfinite(base))|(np.isfinite(pred)&np.isfinite(base)&(abs(pred-base)<=1e-5));key=(float(np.nanmean(score)),-int((~same).sum()));considered+=1
            if key>best_key:best_key=key;best=cfg
    return dict(best,baseline_counts=bc.tolist(),calibration_rows=len(rows),feasible_grid_points=considered,objective=best_key[0])
