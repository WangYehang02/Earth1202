"""Freeze matched optimization budgets, shared normalization and observed peers after all4 frontends."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,resource,shutil,sys
import h5py,numpy as np
G=Path(__file__).resolve().parent;R=G.parent;DS=('hinet','ncedc','scedc','instance')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(8*2**20):h.update(b)
 return h.hexdigest()
def bind(p,absolute=False):
 p=Path(p);return dict(path=str(p.resolve()) if absolute else p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
def load(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def run():
 assert 'torch' not in sys.modules;resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30));assert shutil.disk_usage(G).free>=80*2**30
 parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=DS,required=True);args=parser.parse_args()
 assert read(G/'frozen_frontend'/args.dataset/'FROZEN_FRONTEND_AND_PATCHES_READY_NO_PHASES.json')['new_model_fits']==0
 assert read(G/'ALL_RAW_TRAIN_SHARDS_DUAL_VERIFIED_BEFORE_FRONTEND.json')['all_completed']
 sp=importlib.util.spec_from_file_location('broader_fit_cold_guard',R/'next_project_cold_outer_protection/checker.py');guard=importlib.util.module_from_spec(sp);sp.loader.exec_module(guard)
 ready=read(G/'ALL4_ALLOWED_TRAIN_POPULATIONS_AND_TARGET_CENSUS_READY.json');out={}
 for ds in (args.dataset,):
  src=ready['datasets'][ds];entry=read(G/'frozen_frontend'/ds/'FROZEN_FRONTEND_AND_PATCHES_READY_NO_PHASES.json')
  for k in ('patches','context','index','incremental_fields'):assert bind(R/entry[k]['path'])==entry[k],(ds,k)
  for k in ('observations','identity','targets'):assert bind(R/src[k]['path'])==src[k]
  a=load(R/entry['index']['path']);meta=load(R/src['identity']['path']);rr=a['row_index'];assert np.array_equal(rr,meta['row_index']) and np.array_equal(a['trace_id'],meta['trace_id']) and np.array_equal(a['unit'],meta['group'])
  permission=guard.assert_train_rows_allowed(ds,rr,a['trace_id'],a['unit'],'fit')
  sup=load(R/src['targets']['path']);assert np.array_equal(rr,sup['row_index']) and np.array_equal(a['trace_id'],sup['trace_id'])
  small=sup['matched_small_population'];assert np.array_equal(small,meta['matched_small_population']) and sup['broader_population'].all()
  valid=a['candidate_valid']&np.isfinite(a['times']);known=np.isfinite(sup['y'])|sup['negative'];assert not (np.isfinite(sup['y'])&sup['negative']).any()
  context=np.load(R/entry['context']['path'],mmap_mode='r',allow_pickle=False);assert context.shape==(len(rr),2,19,40)
  count=0;sums=np.zeros(40);squares=np.zeros(40)
  for start in range(0,len(rr),256):
   sl=slice(start,start+256);live=small[sl,None,None]&valid[sl];x=context[sl].astype(np.float64)[live];count+=len(x);sums+=x.sum(0);squares+=np.square(x).sum(0)
  assert count>0;mean=sums/count;scale=np.maximum(np.sqrt(np.maximum(squares/count-mean**2,0)),1e-3)
  folder=G/'fitting_inputs'/ds;folder.mkdir(parents=True,exist_ok=False)
  norm=folder/'MATCHED_SMALL_SHARED_CONTEXT_NORMALIZATION_NO_PHASES.npz'
  with norm.open('xb') as f:np.savez_compressed(f,context_mean=mean,context_scale=scale)
  rows=read(R/src['observations']['path'])['inference'];events=np.array([str(x.get('event_id') or '') for x in rows]);sites=np.array([str(x.get('physical_site_id') or '') for x in rows]);start_epoch=np.array([float(x['trace_start_epoch_s']) for x in rows]);coords=np.array([[float(x.get(k) or 0.) for k in ['station_latitude','station_longitude','station_elevation_m']] for x in rows]);coords[:,2]/=1000
  coordinates_valid=np.isfinite(coords).all(-1)&(abs(coords[:,0])<=90)&(abs(coords[:,1])<=180);peers={}
  for pop,mask in [('matched_small',small),('broader',np.ones(len(rr),bool))]:
   groups={}
   for i in np.flatnonzero(mask):
    if events[i] and sites[i] and coordinates_valid[i] and np.isfinite(start_epoch[i]):groups.setdefault(events[i],[]).append(i)
   peer=np.full((len(rr),6),-1,np.int64);distance=np.full((len(rr),6),np.nan);clock=np.full((len(rr),6),np.nan)
   for members in groups.values():
    ii=np.asarray(members);geo=np.deg2rad(coords[ii,:2])
    for at,i in enumerate(ii):
     lat=geo[:,0]-geo[at,0];lon=geo[:,1]-geo[at,1];h=np.sin(lat/2)**2+np.cos(geo[at,0])*np.cos(geo[:,0])*np.sin(lon/2)**2;dist=6371*2*np.arcsin(np.sqrt(np.clip(h,0,1)))
     chosen=[];seen={sites[i]}
     for local in np.lexsort((rr[ii],dist)):
      j=ii[local]
      if sites[j] in seen or a['unit'][j]!=a['unit'][i]:continue
      chosen.append((j,float(dist[local])));seen.add(sites[j])
      if len(chosen)==6:break
     for slot,(j,d) in enumerate(chosen):peer[i,slot]=j;distance[i,slot]=d;clock[i,slot]=start_epoch[j]-start_epoch[i]
   safe=np.maximum(peer,0);live=peer>=0
   assert np.all(~live|((events[:,None]==events[safe])&(sites[:,None]!=sites[safe])&(a['unit'][:,None]==a['unit'][safe])&mask[safe]))
   packet=folder/(pop+'_OBSERVED_TRAIN_PEERS_NO_PHASES.npz')
   with packet.open('xb') as f:np.savez_compressed(f,row_index=rr,trace_id=a['trace_id'],unit=a['unit'],event_id=events,physical_site_id=sites,station_lat_lon_elevation=coords,station_coordinates_valid=coordinates_valid,peer_index=peer,peer_distance_km=distance,peer_clock_difference=clock,duration=a['duration'],population_mask=mask)
   peers[pop]=bind(packet)
  baseline=[]
  with h5py.File(R/entry['incremental_fields']['path'],'r') as f:
   for i in range(len(rr)):baseline.append(f[f'{i:08d}/encoded/hard_P_S'][1])
  base=folder/'FROZEN_NATIVE_NULL_AWARE_BASELINE_NO_PHASES.npz'
  with base.open('xb') as f:np.savez_compressed(f,row_index=rr,baseline=np.asarray(baseline))
  out[ds]=dict(index=entry['index'],patches=entry['patches'],context=bind(R/entry['context']['path'],absolute=True),targets=src['targets'],normalization=bind(norm),graph_metadata=peers,native_baseline=bind(base),raw_matched_budget_steps=max(2000,min(32000,int(np.ceil(4*(valid&known[:,:,None]).sum()/128)))),graph_each_arm_matched_budget_steps=max(2000,min(16000,int(np.ceil(4*known.sum()/16)))),broader_known_phase_candidate_counts=[int((valid[:,p]&known[:,p,None]).sum()) for p in (0,1)],matched_small_rows=int(small.sum()),broader_rows=len(rr),shared_normalization_rows=int(small.sum()),permission=permission,all_phase_values_designated_TRAIN_only=True)
  write(folder/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json',out[ds]);print('MATCHED_POPULATION_FIT_INPUTS_READY',ds,out[ds]['raw_matched_budget_steps'],out[ds]['graph_each_arm_matched_budget_steps'],flush=True)
 if all((G/'fitting_inputs'/ds/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json').exists() for ds in DS):
  combined={ds:read(G/'fitting_inputs'/ds/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json') for ds in DS}
  write(G/'ALL4_MATCHED_POPULATION_FIXED_FIT_INPUTS_READY.json',dict(utc=now(),datasets=combined,new_model_fits=0,new_CAL_TEST_EARLY_phase_values_read=False,current_source_values_read=False,shared_update_budgets_within_library=True,readiness_processing_order_only_changed=True))
 assert 'torch' not in sys.modules
if __name__=='__main__':run()
