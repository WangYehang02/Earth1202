"""Unlabelled4-second raw/probability patches around automatic native candidates."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,resource,shutil,sys,time
import h5py,numpy as np
W=Path(__file__).resolve().parent;R=W.parent;A=R/'next_all4_dense_event_peer_lag_frontend_TRAIN_20261201';V=R/'next_all4_frozen_full_method_validation_readiness_20261201'
def read(p):return json.loads(Path(p).read_text())
def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8388608):h.update(b)
    return dict(path=p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=h.hexdigest())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False)
def run():
    assert 'torch' not in sys.modules;resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30));plan=read(W/'RAW_RESIDUAL_WAVEFORM_METHOD_PRELOCK.json');assert plan['input_preparation_labels_allowed']==False
    sp=importlib.util.spec_from_file_location('raw_observed_train_reader',V/'prepare_native_lineage_replay_CPU.py');U=importlib.util.module_from_spec(sp);sp.loader.exec_module(U)
    sp=importlib.util.spec_from_file_location('raw_zne_io',V/'native_lineage_replay_20261201_225921/native/seisbench_io.py');reader=importlib.util.module_from_spec(sp);sp.loader.exec_module(reader)
    W.joinpath('data').mkdir(exist_ok=False);out={};start=time.monotonic();total=0
    for ds in ('hinet','ncedc','scedc','instance'):
        rows,projection=U.projection(ds);enc=read(A/'encoded'/ds/'ENCODER_DONE.json')
        with np.load(enc['state']['path'],allow_pickle=False) as f:a={k:f[k] for k in ('row_index','unit','times','candidate_valid','fit_mask','held_mask','duration')}
        n=len(a['row_index']);shape=(n,2,19,6,401);required=int(np.prod(shape))*2;total+=required;assert total<=4*2**30 and shutil.disk_usage(W).free>=80*2**30+required
        folder=W/'data'/ds;folder.mkdir();path=folder/'AUTOMATIC_CANDIDATE_RAW_PROB_4S_FLOAT16.npy';patch=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=shape);patch[:]=0
        with h5py.File(U.D/'curves'/f'{ds}_train/curves.h5','r') as curves:
            for i,rid in enumerate(a['row_index']):
                row=rows[int(rid)];wave,valid=U.raw(row,reader);g=curves[f'{int(rid):08d}'];assert g.attrs['trace_id']==str(row['trace_id']) and np.array_equal(valid,g['valid'][:]);pp=g['phaseP'][:];ps=g['phaseS'][:];qp=g['eqcctP'][:]
                tick=np.rint(np.nan_to_num(a['times'][i],nan=0.)*100).astype(int);grid=tick[:,:,None]+np.arange(-200,201);inside=(grid>=0)&(grid<len(valid));clamped=np.clip(grid,0,len(valid)-1);live=inside&valid[clamped]&a['candidate_valid'][i,:, :,None]&np.isfinite(a['times'][i,:, :,None]);x=wave[:,clamped].transpose(1,2,0,3);x=np.where(live[:,:,None],x,0.);count=np.maximum(live.sum(-1),1);rms=np.sqrt((x.astype(np.float64)**2).sum((-1,-2))/(3*count));x=np.clip(x/np.maximum(rms[:,:,None,None],1e-10),-12,12)
                prob=np.stack((.5*(pp+qp)[clamped],ps[clamped],live),axis=2);prob=np.where(live[:,:,None],prob,0.);patch[i]=np.concatenate((x,prob),axis=2).astype(np.float16)
                if (i+1)%250==0:patch.flush();print('RAW_4S_PATCHES_PREPARATION',ds,i+1,n,flush=True)
        patch.flush();del patch
        index=folder/'AUTOMATIC_PATCH_INDEX_AND_ROLES_NO_LABELS.npz'
        with index.open('xb') as f:np.savez_compressed(f,**a)
        reference=read(A/'data'/ds/'HEAD_INPUTS_READY_NO_LABEL_VALUES.json')
        out[ds]=dict(rows=n,patches=bind(path),index=bind(index),frozen_context_features=enc['features'],TRAIN_fit_supervision_binding=reference['fit_labels'],source_projection=projection);write(folder/'INPUTS_READY_NO_LABELS.json',out[ds]);print('RAW_4S_PATCHES_READY',ds,n,required,flush=True)
    write(W/'ALL4_RAW_RESIDUAL_PATCH_INPUTS_READY_NO_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=out,total_patch_bytes=total,patch_samples=401,channels=['Z','N','E','mean_M01P_M05P','M01S','observed_valid'],new_fits=0,TRAIN_phase_values_read=False,current_source_values_read=False,CAL_TEST_EARLY_access=False,elapsed_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024));assert 'torch' not in sys.modules
if __name__=='__main__':run()
