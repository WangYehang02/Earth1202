"""No label/source lookup: frozen local states and observed-station graph inputs."""
from pathlib import Path
import sys,numpy as np
H=Path(__file__).resolve().parent;R=H.parent
P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1'
sys.path.insert(0,str(P))
from keep_io import read,load,bind,write

def inputs(ds):
    entry=read(H/'ALL4_GRAPH_TRAIN_INPUTS_READY_NO_PHASES.json')['datasets'][ds]
    for key in ('local_states','context','statistics','baseline','metadata'):
        assert bind(R/entry[key]['path'])==entry[key],(ds,key)
    a=load(R/entry['local_states']['path']);m=load(R/entry['metadata']['path'])
    stats=load(R/entry['statistics']['path'],('context_mean','context_scale'))
    context=np.load(R/entry['context']['path'],mmap_mode='r',allow_pickle=False)
    base=load(R/entry['baseline']['path'],('row_index','baseline'))
    assert np.array_equal(a['row_index'],m['row_index']) and np.array_equal(a['row_index'],base['row_index'])
    time=a['coarse_times'];valid=a['candidate_valid']&np.isfinite(time);duration=a['duration']
    normalized=np.clip((context.astype(np.float32)-stats['context_mean'])/stats['context_scale'],-8,8)
    phase=np.broadcast_to(np.eye(2,dtype=np.float32)[None,:,None,:],time.shape+(2,))
    relative=np.nan_to_num(time/duration[:,None,None],nan=0.,posinf=0.,neginf=0.)
    delta=np.nan_to_num((time-base['baseline'][:,:,None])/duration[:,None,None],nan=0.,posinf=0.,neginf=0.)
    close=np.isfinite(base['baseline'][:,:,None])&(abs(time-base['baseline'][:,:,None])<=.1000001)
    node=np.concatenate((a['latent'],a['probability'],normalized,phase,np.clip(relative,-1,1)[...,None],np.clip(delta,-1,1)[...,None],close[...,None]),-1).astype(np.float32)
    assert node.shape==time.shape+(179,) and np.isfinite(node).all()
    node[~valid]=0.
    peer=m['peer_index'];live=peer>=0;safe=np.maximum(peer,0)
    assert np.all(~live|(m['unit'][:,None]==m['unit'][safe]))
    assert np.all(~live|(m['event_id'][:,None]==m['event_id'][safe]))
    assert np.all(~live|(m['physical_site_id'][:,None]!=m['physical_site_id'][safe]))
    a.update(node=node.reshape(len(node),38,179),metadata=m,baseline=base['baseline'],time=np.nan_to_num(time,nan=0.).reshape(len(node),38).astype(np.float32),valid=valid.reshape(len(node),38),peer=safe,peer_live=live)
    return a

def numpy_batch(a,row):
    m=a['metadata'];peer=a['peer'][row];b=len(row)
    rv=a['valid'][peer]&a['peer_live'][row,:,None]
    elevation=m['station_lat_lon_elevation'][peer,2]-m['station_lat_lon_elevation'][row,None,2]
    clock=np.nan_to_num(m['peer_clock_difference'][row],nan=0.)
    distance=np.nan_to_num(m['peer_distance_km'][row],nan=0.,posinf=0.)
    return (a['node'][row],a['node'][peer].reshape(b,228,179),a['valid'][row],rv.reshape(b,228),a['time'][row],a['time'][peer].reshape(b,228),np.repeat(clock,38,axis=1).astype(np.float32),np.repeat(distance,38,axis=1).astype(np.float32),np.repeat(np.nan_to_num(elevation,nan=0.),38,axis=1).astype(np.float32))

def torch_batch(a,row,torch):
    return tuple(torch.as_tensor(v,device='cuda') for v in numpy_batch(a,row))
