"""Cache frozen local NN states on all TRAIN observations; never load phase labels."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,subprocess,sys
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1'
P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1'
sys.path[:0]=[str(W),str(P)]
from keep_io import read,write,bind,load
parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=('raw_wave_and_prob','prob_only_wave_zero'),required=True);parser.add_argument('--gpu-uuid',required=True);args=parser.parse_args()
def free():return int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip())*2**20
def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(H).free>=80*2**30
def run():
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid and free()>=9*2**30
    pre=read(H/'INPUT_CACHE_PRELOCK_NO_NEW_MODEL_FIT.json')
    assert bind(__file__)['sha256']==pre['cache_code']['sha256']
    assert read(W/'INPUTS_DUAL_VERIFIED_BEFORE_GPU.json')['healthy_verified']
    models=read(W/'ALL8_RAW_NEURAL_WEIGHTS_POLICIES_AND_FIELDS_FROZEN_NO_HELD_LABELS.json')
    inputs=read(W/'ALL4_RAW_RESIDUAL_PATCH_INPUTS_READY_NO_LABELS.json')
    import torch
    from model import LocalResidualPosterior
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    out=H/'local_states'/args.arm;out.mkdir(parents=True,exist_ok=False);records={}
    for ds,entry in inputs['datasets'].items():
        assert bind(R/entry['index']['path'])==entry['index'];a=load(R/entry['index']['path'])
        pp=R/entry['patches']['path'];assert pp.stat().st_size==entry['patches']['bytes'];patch=np.load(pp,mmap_mode='r',allow_pickle=False)
        cp=Path(entry['frozen_context_features']['path'].replace('/data/mnt_data/','/mnt/'));context=np.load(cp,mmap_mode='r',allow_pickle=False)
        record=models['datasets'][ds][args.arm];assert bind(R/record['checkpoint']['path'])==record['checkpoint'];saved=torch.load(R/record['checkpoint']['path'],map_location='cpu',weights_only=True)
        mean=saved['context_mean'].numpy();scale=saved['context_scale'].numpy();model=LocalResidualPosterior().cuda();model.load_state_dict(saved['state']);model.eval().requires_grad_(False)
        state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
        before=state();capture={}
        def hook(module,arguments):capture['latent']=arguments[0]
        handle=model.null.register_forward_pre_hook(hook)
        valid=a['candidate_valid']&np.isfinite(a['times']);indices=np.argwhere(valid);n=len(a['row_index']);prob=np.zeros((n,2,19,102),np.float16);prob[:,:,:,101]=1.;latent=np.zeros((n,2,19,32),np.float16)
        with torch.inference_mode():
            for start in range(0,len(indices),128):
                original=indices[start:start+128];real=len(original);batch=original if real==128 else np.concatenate((original,np.repeat(original[-1:],128-real,axis=0)));row,phase,slot=batch.T
                x=patch[row,phase,slot].astype(np.float32);c=np.clip((context[row,phase,slot].astype(np.float32)-mean)/scale,-8,8).astype(np.float32)
                if args.arm=='prob_only_wave_zero':x[:,:3]=0.
                with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(torch.as_tensor(x,device='cuda'),torch.as_tensor(c,device='cuda'),torch.as_tensor(phase,device='cuda'))
                prob[tuple(original.T)]=logit.float().softmax(-1).cpu().numpy().astype(np.float16)[:real];latent[tuple(original.T)]=capture['latent'].float().cpu().numpy().astype(np.float16)[:real]
                if start%12800==0:guard()
        handle.remove();assert state()==before
        previous=load(R/record['prediction']['path'],('row_index','probability'));lu={int(v):i for i,v in enumerate(a['row_index'])};ii=np.array([lu[int(v)] for v in previous['row_index']]);exact=np.array_equal(prob[ii],previous['probability'])
        if not exact:
            failure=dict(dataset=ds,arm=args.arm,max_abs_difference=float(np.max(abs(prob[ii].astype(float)-previous['probability'].astype(float)))),new_fits=0,held_labels_read=False)
            write(out/f'{ds}_EXACT_BATCH_REPRODUCTION_FAILURE.json',failure)
            raise AssertionError(failure)
        target=out/f'{ds}_ALL_TRAIN_FROZEN_LOCAL_STATES_NO_LABELS.npz'
        with target.open('xb') as f:np.savez_compressed(f,row_index=a['row_index'],unit=a['unit'],probability=prob,latent=latent,coarse_times=a['times'],candidate_valid=valid,offset_valid=patch[:,:,:,5,150:251]>.5,duration=a['duration'])
        records[ds]=dict(output=bind(target),rows=n,exact_policy_and_query_probability_reproduction=True,checkpoint=record['checkpoint'],weights_unchanged=True)
        print('ALL_TRAIN_FROZEN_LOCAL_STATES',ds,args.arm,n,flush=True)
    write(out/'ALL4_LOCAL_STATE_CACHE_READY_NO_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),arm=args.arm,datasets=records,new_neural_fits=0,new_CPU_fits=0,new_threshold_selections=0,phase_values_read=False,current_source_values_read=False,CAL_TEST_EARLY_access=False,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
if __name__=='__main__':run()
