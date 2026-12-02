"""Source-free residual posterior interpretation, without any training-label I/O."""
import numpy as np
OFFSETS=np.arange(-50,51,dtype=float)/100

def fields(prob,times,valid,baseline,offset_valid,duration):
    p=np.asarray(prob[...,:101],float)*offset_valid;cs=np.concatenate((np.zeros(p.shape[:-1]+(1,)),np.cumsum(np.pad(p,[(0,0)]*(p.ndim-1)+[(10,10)]),axis=-1)),axis=-1);band=cs[...,21:]-cs[...,:-21]
    live=(times[:,:,:,None]+OFFSETS>=0)&(times[:,:,:,None]+OFFSETS<duration[:,None,None,None])&offset_valid&valid[:,:,:,None]
    best=np.where(live,band-1e-12*abs(OFFSETS),-np.inf).argmax(-1);proposal=times+OFFSETS[best];mass=np.take_along_axis(band,best[:,:,:,None],axis=-1)[:,:,:,0];mass=np.where(valid,mass,0.)
    distance=np.where(np.isfinite(times)&np.isfinite(baseline[:,:,None]),abs(times-baseline[:,:,None]),np.inf);index=distance.argmin(-1);index[~np.isfinite(baseline)]=18
    keep=np.take_along_axis(band[:,:,:,50],index[:,:,None],axis=2)[:,:,0];assert np.all((np.min(distance,axis=-1)<=1e-4)|~np.isfinite(baseline))
    return dict(times=proposal,mass=mass,keep_mass=keep,baseline=baseline,valid=valid&np.isfinite(proposal))

def decode(f,parent_F1,gamma,keep_finite=True):
    old=f['baseline'];prior=np.asarray(parent_F1);g=np.array([np.inf if x is None else x for x in gamma]);time=np.concatenate((old[:,:,None],f['times'],np.full(old.shape+(1,),np.nan)),axis=2);utility=np.concatenate((np.where(np.isfinite(old),f['keep_mass']-prior[None]/2,0.)[:,:,None],np.where(f['valid'],f['mass']-prior[None,:,None]/2,-np.inf),np.zeros(old.shape+(1,))),axis=2)
    if keep_finite:utility[:,:,-1]=np.where(np.isfinite(old),-np.inf,0.)
    best=utility.argmax(-1);gain=np.take_along_axis(utility,best[:,:,None],2)[:,:,0]-utility[:,:,0];out=np.take_along_axis(time,best[:,:,None],2)[:,:,0];out=np.where(gain>g[None]+1e-12,out,old)
    conflict=np.isfinite(out).all(1)&(out[:,0]>=out[:,1]);out[conflict]=old[conflict]
    if keep_finite:assert not (np.isfinite(old)&~np.isfinite(out)).any()
    return out
