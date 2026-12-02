"""Chunked observation-only node179 and population-restricted station graph assembly."""
from pathlib import Path
import sys
import numpy as np
G=Path(__file__).resolve().parent;R=G.parent;H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1'
sys.path[:0]=[str(P),str(H)]
from keep_io import read,load,bind
from graph_inputs import numpy_batch,torch_batch

def node179(latent,probability,context,norm,time,candidate_valid,duration,baseline,active=None):
    n=len(time);assert time.shape==(n,2,19) and latent.shape==(n,2,19,32) and probability.shape==(n,2,19,102) and context.shape==(n,2,19,40)
    assert np.asarray(norm['context_mean']).shape==np.asarray(norm['context_scale']).shape==(40,) and (norm['context_scale']>0).all()
    assert duration.shape==(n,) and baseline.shape==(n,2) and (duration>0).all()
    valid=candidate_valid&np.isfinite(time)
    if active is not None:assert active.shape==(n,);valid=valid&active[:,None,None]
    result=np.empty((n,2,19,179),np.float32)
    for start in range(0,n,128):
        sl=slice(start,start+128);t=time[sl];d=duration[sl,None,None];base=baseline[sl]
        normalized=np.clip((context[sl].astype(np.float32)-norm['context_mean'])/norm['context_scale'],-8,8)
        phase=np.broadcast_to(np.eye(2,dtype=np.float32)[None,:,None,:],t.shape+(2,))
        relative=np.nan_to_num(t/d,nan=0.,posinf=0.,neginf=0.)
        delta=np.nan_to_num((t-base[:,:,None])/d,nan=0.,posinf=0.,neginf=0.)
        close=np.isfinite(base[:,:,None])&(abs(t-base[:,:,None])<=.1000001)
        # Preserve the old F concatenate->float32 numerical contract in bounded chunks.
        block=np.concatenate((latent[sl],probability[sl],normalized,phase,np.clip(relative,-1,1)[...,None],np.clip(delta,-1,1)[...,None],close[...,None]),-1).astype(np.float32)
        block[~valid[sl]]=0.;assert np.isfinite(block).all();result[sl]=block
    return result.reshape(n,38,179)

def inputs(ds,population,split='TRAIN'):
    assert population in ('matched_small','broader') and split in ('TRAIN','CAL')
    rec=read(G/'local_cache'/population/ds/'TRAIN_AND_CAL_LOCAL_CACHE_FROZEN_NO_LABELS.json')
    for k in ('normalization',):assert bind(R/rec[k]['path'])==rec[k]
    ref=rec['splits'][split];assert bind(R/ref['fields']['path'])==ref['fields']
    a=load(R/ref['fields']['path']);norm=load(R/rec['normalization']['path'],('context_mean','context_scale'))
    if split=='TRAIN':
        src=read(G/'ALL4_MATCHED_POPULATION_FIXED_FIT_INPUTS_READY.json')['datasets'][ds]
        meta=src['graph_metadata'][population];base_ref=src['native_baseline']
        assert bind(R/meta['path'])==meta and bind(R/base_ref['path'])==base_ref
        base=load(R/base_ref['path'],('row_index','baseline'));assert np.array_equal(base['row_index'],a['row_index'])
        baseline=base['baseline']
    else:
        src=read(H/'DEVELOPMENT_CAL_GRAPH_v1/ALL4_GRAPH_CAL_INPUTS_READY_NO_PHASES.json')['datasets'][ds]
        meta=src['metadata'];assert bind(R/meta['path'])==meta
        base=load(R/src['raw_inputs']['metadata']['path'],('row_index','baseline','trace_id'))
        assert np.array_equal(a['row_index'],base['row_index']);baseline=base['baseline']
    m=load(R/meta['path']);assert np.array_equal(a['row_index'],m['row_index'])
    if 'trace_id' in a and 'trace_id' in m:assert np.array_equal(a['trace_id'],m['trace_id'])
    context_path=Path(ref['source_context']['path']);context_path=context_path if context_path.is_absolute() else R/context_path
    context=np.load(context_path,mmap_mode='r',allow_pickle=False)
    time=a['coarse_times'];valid=a['candidate_valid']&np.isfinite(time);duration=a['duration']
    active=np.asarray(m['population_mask'],bool) if split=='TRAIN' else np.ones(len(time),bool)
    if split=='TRAIN':
        assert np.array_equal(a['local_encoded_row_mask'],active)
        valid&=active[:,None,None]
    node=node179(a['latent'],a['probability'],context,norm,time,valid,duration,baseline,active)
    peer=m['peer_index'];safe=np.maximum(peer,0);assert safe.max(initial=0)<len(time)
    live=(peer>=0)&np.isfinite(m['peer_clock_difference'])&np.isfinite(m['peer_distance_km'])
    if 'station_coordinates_valid' in m:live&=m['station_coordinates_valid'][:,None]&m['station_coordinates_valid'][safe]
    if split=='TRAIN':
        assert np.all(~live|(active[:,None]&active[safe]))
        assert np.all(~live|(m['unit'][:,None]==m['unit'][safe]))
    assert np.all(~live|((m['event_id'][:,None]==m['event_id'][safe])&(m['event_id'][:,None]!='')&(m['physical_site_id'][:,None]!=m['physical_site_id'][safe])))
    return dict(row_index=a['row_index'],trace_id=m.get('trace_id',a.get('trace_id')),unit=m.get('unit'),node=node,metadata=m,baseline=baseline,time=np.nan_to_num(time,nan=0.).reshape(len(time),38).astype(np.float32),valid=valid.reshape(len(time),38),coarse_times=time,candidate_valid=valid,duration=duration,peer=safe,peer_live=live,population_mask=active)
