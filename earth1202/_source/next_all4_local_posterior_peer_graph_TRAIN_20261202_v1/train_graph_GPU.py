"""One fixed-budget observed-peer graph fit and TRAIN-only adoption policy."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,subprocess,sys,time
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1'
LIBS=('hinet','ncedc','scedc','instance');ARMS=('with_peers','zero_peer')
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=LIBS,required=True);parser.add_argument('--arm',choices=ARMS,required=True);parser.add_argument('--gpu-uuid',required=True);args=parser.parse_args()
from graph_inputs import inputs,torch_batch,read,write,load,bind
from graph_method import fields,select,decode
OUT=H/'graph_models'/args.dataset/args.arm
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def free():return int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip())*2**20
def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(H).free>=80*2**30

def run():
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid and free()>=9*2**30
    pre=read(H/'GRAPH_IMPLEMENTATION_PRELOCK_BEFORE_FIRST_FIT.json')
    for name,value in pre['code'].items():assert bind(H/name)==value,name
    assert read(H/'GRAPH_ENGINEERING_PREFLIGHT_NO_FIT.json')['all_passed']
    a=inputs(args.dataset);sup=load(W/'data'/args.dataset/'FIT_AND_POLICY_ONLY_SUPERVISION_NO_HELD_PHASES.npz')
    assert np.array_equal(sup['row_index'],a['row_index'])
    assert np.isnan(sup['y'][sup['query_held']]).all() and not sup['negative'][sup['query_held']].any()
    for role in ('fit','policy_cal','query_held'):assert np.array_equal(sup[role],a['metadata'][role])
    for x,y in (('fit','policy_cal'),('fit','query_held'),('policy_cal','query_held')):assert not (set(a['unit'][sup[x]])&set(a['unit'][sup[y]]))
    known=np.isfinite(sup['y'])|sup['negative'];pools=[np.flatnonzero(sup['fit']&known[:,ph]) for ph in (0,1)];assert all(len(p)>0 for p in pools)
    OUT.mkdir(parents=True,exist_ok=False)
    write(OUT/'FIT_START_LOCK.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,gpu_uuid=args.gpu_uuid,steps=2000,batch=16,prelock=bind(H/'GRAPH_IMPLEMENTATION_PRELOCK_BEFORE_FIRST_FIT.json'),TRAIN_supervision=bind(W/'data'/args.dataset/'FIT_AND_POLICY_ONLY_SUPERVISION_NO_HELD_PHASES.npz'),query_held_labels_absent=True,CAL_TEST_EARLY_access=False))
    import torch
    from graph_model import CandidatePeerGraph
    torch.set_num_threads(2);torch.set_num_interop_threads(1);seed=20271202+100*LIBS.index(args.dataset);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=CandidatePeerGraph().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,foreach=False)
    state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    initial=state();digest=hashlib.sha256();history=[];started=time.monotonic();step=0;no_peer=args.arm=='zero_peer'
    try:
        model.train()
        for step in range(1,2001):
            phase=np.tile(np.arange(2),8);rng.shuffle(phase);row=np.empty(16,int)
            for ph in (0,1):
                mask=phase==ph;row[mask]=rng.choice(pools[ph],size=int(mask.sum()))
            digest.update(np.stack((row,phase),-1).astype(np.int64).tobytes())
            valid=a['candidate_valid'][row,phase]&np.isfinite(a['coarse_times'][row,phase]);positive=np.isfinite(sup['y'][row,phase]);correct=positive[:,None]&valid&(abs(a['coarse_times'][row,phase]-sup['y'][row,phase,None])<=.1000001)
            target=np.zeros((16,20),np.float32);number=correct.sum(-1);target[:,:19]=correct/np.maximum(number[:,None],1);target[:,19]=number==0
            assert np.allclose(target.sum(-1),1.) and np.isfinite(target).all()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(*torch_batch(a,row,torch),no_peer=no_peer)
            logit=out[torch.arange(16,device='cuda'),torch.as_tensor(phase,device='cuda')].float();t=torch.as_tensor(target,device='cuda');live=torch.as_tensor(valid,device='cuda')
            ce=-(t*logit.log_softmax(-1)).sum(-1).mean()
            bce=torch.nn.functional.binary_cross_entropy_with_logits(logit[:,:19],torch.as_tensor(correct.astype(np.float32),device='cuda'),reduction='none')
            bce=((bce*live).sum(-1)/live.sum(-1).clamp_min(1)).mean();loss=ce+.2*bce
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%25==0:guard()
            if step%200==0:
                history.append(dict(step=step,loss=float(loss.detach()),listwise=float(ce.detach()),pointwise=float(bce.detach())))
                print('GRAPH_TRAIN',args.dataset,args.arm,step,round(float(loss.detach()),5),'elapsed',round(time.monotonic()-started,2),flush=True)
        checkpoint=OUT/'STEP2000_GRAPH_MODEL.pt'
        with checkpoint.open('xb') as f:torch.save(dict(state=model.state_dict(),step=2000,source_sha256=bind(H/'graph_model.py')['sha256']),f)
        write(OUT/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json',dict(utc=now(),checkpoint=bind(checkpoint),steps=2000,optimizer_steps=2000,new_neural_fits=1,new_CPU_fits=0,CAL_TEST_EARLY_access=False))
        model.eval().requires_grad_(False);frozen=state();selected=np.flatnonzero(sup['policy_cal']|sup['query_held']);score=np.zeros((len(selected),2,20),np.float16)
        with torch.inference_mode():
            for start in range(0,len(selected),16):
                original=selected[start:start+16];real=len(original);row=original if real==16 else np.r_[original,np.repeat(original[-1],16-real)]
                with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(*torch_batch(a,row,torch),no_peer=no_peer)
                score[start:start+real]=logit.float().sigmoid().cpu().numpy().astype(np.float16)[:real]
                if start%512==0:guard()
        assert frozen==state();valid=a['candidate_valid'][selected];f=fields(score,a['coarse_times'][selected],valid,a['baseline'][selected]);cfg=select(f,sup['y'][selected],sup['negative'][selected],sup['policy_cal'][selected])
        prediction=OUT/'POLICY_AND_QUERY_GRAPH_FIELDS_NO_LABELS.npz'
        with prediction.open('xb') as out:np.savez_compressed(out,row_index=a['row_index'][selected],unit=a['unit'][selected],policy_cal=sup['policy_cal'][selected],query_held=sup['query_held'][selected],baseline=a['baseline'][selected],primary_keep_finite=decode(f,cfg['parent_F1'],cfg['gamma'],True),secondary_NULL_aware=decode(f,cfg['parent_F1'],cfg['gamma'],False),graph_quality=score,coarse_times=a['coarse_times'][selected],candidate_valid=valid,duration=a['duration'][selected])
        write(OUT/'GRAPH_MODEL_AND_TRAIN_POLICY_FROZEN.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,checkpoint=bind(checkpoint),prediction=bind(prediction),policy=cfg,steps=2000,optimizer_steps=2000,initial_model_hash=initial,training_sample_hash=digest.hexdigest(),weights_unchanged_after_freeze=True,fit_rows=int(sup['fit'].sum()),policy_rows=int(sup['policy_cal'].sum()),query_held_rows=int(sup['query_held'].sum()),new_neural_fits=1,new_CPU_fits=0,new_threshold_pair_selections=1,new_threshold_parameters=2,query_held_labels_read=False,CAL_TEST_EARLY_access=False,training_loss=history,elapsed_s=time.monotonic()-started,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu_uuid=args.gpu_uuid,model_sha256=bind(H/'graph_model.py')['sha256']))
        print('GRAPH_MODEL_AND_POLICY_FROZEN',args.dataset,args.arm,cfg['gamma'],'NEW_NN_FIT',1,flush=True)
    except BaseException as error:
        write(OUT/'FAILURE_PRESERVED.json',dict(utc=now(),error=repr(error),last_step=step,fit_complete=(OUT/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json').exists(),query_held_labels_read=False,CAL_TEST_EARLY_access=False))
        with (OUT/'FAILED_LAST_STATE.pt').open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=step),f)
        raise
if __name__=='__main__':run()
