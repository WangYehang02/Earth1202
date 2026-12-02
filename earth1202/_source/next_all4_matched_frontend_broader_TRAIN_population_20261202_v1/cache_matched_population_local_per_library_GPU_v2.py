"""Frozen matched TRAIN CNN states on population-limited TRAIN and common CAL observations."""
from pathlib import Path
import argparse,datetime,hashlib,mmap,os,resource,shutil,subprocess,sys
import numpy as np
G=Path(__file__).resolve().parent;R=G.parent;W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path.insert(0,str(P))
from keep_io import read,write,load,bind

def run():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--population',choices=('matched_small','broader'),required=True);p.add_argument('--gpu-uuid',required=True);args=p.parse_args()
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17' and os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid
    free=lambda:int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())*2**20
    def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(G).free>=80*2**30
    assert free()>=9*2**30 and read(G/'MATCHED_COMBINED_PIPELINE_CODE_DUAL_VERIFIED_BEFORE_START.json')['both_hosts_verified']
    assert read(G/(args.dataset+'_MATCHED_RAW_PAIR_DUAL_VERIFIED_BEFORE_GRAPH.json'))['both_hosts_verified']
    lock=read(G/'MATCHED_COMBINED_PIPELINE_IMPLEMENTATION_PRELOCK_v3.json')
    for b in lock['code'].values():assert bind(R/b['path'])==b
    record=read(G/(args.dataset+'_MATCHED_RAW_PAIR_FROZEN_NO_CAL_READOUT.json'))['populations'][args.population];assert bind(R/record['checkpoint']['path'])==record['checkpoint']
    entry=read(G/'fitting_inputs'/args.dataset/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json')
    cal=read(W/'DEVELOPMENT_CAL_RAW_v1/ALL4_RAW_CAL_INPUTS_READY_NO_LABELS.json')['datasets'][args.dataset]
    # Source schema only: never load any phase-target file during frozen caching.
    identity_ref=read(G/'ALL4_ALLOWED_TRAIN_POPULATIONS_AND_TARGET_CENSUS_READY.json')['datasets'][args.dataset]['identity']
    identity=load(R/identity_ref['path'],('row_index','matched_small_population','broader_population'))
    active=identity['matched_small_population'] if args.population=='matched_small' else identity['broader_population']
    import torch
    sys.path.insert(0,str(W));from model import LocalResidualPosterior
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    saved=torch.load(R/record['checkpoint']['path'],map_location='cpu',weights_only=True);mean=saved['context_mean'].numpy();scale=saved['context_scale'].numpy()
    model=LocalResidualPosterior().cuda();model.load_state_dict(saved['state']);model.eval().requires_grad_(False)
    state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();before=state();capture={}
    def hook(module,args):capture['latent']=args[0]
    handle=model.null.register_forward_pre_hook(hook)
    folder=G/'local_cache'/args.population/args.dataset;folder.mkdir(parents=True,exist_ok=False);records={}
    norm=folder/'OBSERVABLE_SHARED_CONTEXT_NORMALIZATION_NO_LABELS.npz'
    with norm.open('xb') as f:np.savez_compressed(f,context_mean=mean,context_scale=scale)
    for split in ('TRAIN','CAL'):
        source=dict(metadata=entry['index'],patches=entry['patches'],context=entry['context']) if split=='TRAIN' else cal
        a=load(R/source['metadata']['path']);assert split!='TRAIN' or np.array_equal(a['row_index'],identity['row_index'])
        patch=np.load(R/source['patches']['path'],mmap_mode='r',allow_pickle=False)
        contextpath=Path(source['context']['path']);contextpath=contextpath if contextpath.is_absolute() else R/contextpath
        context=np.load(contextpath,mmap_mode='r',allow_pickle=False)
        time=a['times'];valid=a['candidate_valid']&np.isfinite(time);local_mask=active if split=='TRAIN' else np.ones(len(time),bool)
        indices=np.argwhere(valid&local_mask[:,None,None]);prob=np.zeros(time.shape+(102,),np.float16);prob[...,101]=1.;latent=np.zeros(time.shape+(32,),np.float16)
        with torch.inference_mode():
            for start in range(0,len(indices),128):
                at=indices[start:start+128];real=len(at);batch=at if real==128 else np.r_[at,np.repeat(at[-1:],128-real,axis=0)];row,phase,slot=batch.T
                x=patch[row,phase,slot].astype(np.float32);c=np.clip((context[row,phase,slot].astype(np.float32)-mean)/scale,-8,8).astype(np.float32)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=model(torch.as_tensor(x,device='cuda'),torch.as_tensor(c,device='cuda'),torch.as_tensor(phase,device='cuda'))
                prob[tuple(at.T)]=out.float().softmax(-1).cpu().numpy().astype(np.float16)[:real];latent[tuple(at.T)]=capture['latent'].float().cpu().numpy().astype(np.float16)[:real]
                if start%12800==0:patch._mmap.madvise(mmap.MADV_DONTNEED);guard()
        target=folder/f'{split}_LOCAL_LATENT32_POSTERIOR102_NO_LABELS.npz'
        payload=dict(row_index=a['row_index'],trace_id=a.get('trace_id'),coarse_times=time,candidate_valid=valid,duration=a['duration'],latent=latent,probability=prob,local_encoded_row_mask=local_mask)
        assert payload['trace_id'] is not None and not any(k in payload for k in ('y','truth','negative','source'))
        with target.open('xb') as f:np.savez_compressed(f,**payload)
        records[split]=dict(fields=bind(target),source_metadata=source['metadata'],source_context=source['context'],rows=len(time),encoded_rows=int(local_mask.sum()),valid_candidate_nodes=len(indices))
        assert state()==before;print('MATCHED_LOCAL_CACHE_FROZEN',args.dataset,args.population,split,len(time),int(local_mask.sum()),flush=True)
        del a,patch,context,prob,latent,payload
    handle.remove()
    write(folder/'TRAIN_AND_CAL_LOCAL_CACHE_FROZEN_NO_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=args.dataset,population=args.population,splits=records,normalization=bind(norm),checkpoint=record['checkpoint'],weights_unchanged=True,new_model_fits=0,phase_target_values_read=False,TEST_EARLY_access=False,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
if __name__=='__main__':run()
