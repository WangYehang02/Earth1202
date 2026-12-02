"""Exactly one admitted matched-arm residual posterior fit and TRAIN-only policy."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,subprocess,sys,time
import numpy as np
W=Path(__file__).resolve().parent;R=W.parent;LIBS=('hinet','ncedc','scedc','instance');ARMS=('raw_wave_and_prob','prob_only_wave_zero')
parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=LIBS,required=True);parser.add_argument('--arm',choices=ARMS,required=True);parser.add_argument('--gpu-uuid',required=True);args=parser.parse_args();OUT=W/'models'/args.dataset/args.arm
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    s=json.dumps(x,indent=2,allow_nan=False)
    with Path(p).open('x') as f:f.write(s)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while x:=f.read(8388608):h.update(x)
    return h.hexdigest()
def bind(p):
    p=Path(p);return dict(path=p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
def resolve(p):return Path(str(p).replace('/data/mnt_data/yehang/','/mnt/yehang/'))
def free():return int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip())*2**20
def guard():
    if free()<6*2**30:raise RuntimeError('Resource guard: GPU free memory below6GiB')
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(W).free>=80*2**30
def run():
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid and free()>=9*2**30
    assert read(W/'INPUTS_DUAL_VERIFIED_BEFORE_GPU.json')['healthy_verified'];pre=read(W/'RAW_RESIDUAL_ARCHITECTURE_AND_DECODER_PRELOCK.json')
    for name,digest in pre['code'].items():assert sha(W/name)==digest,name
    implementation=read(W/'RAW_TRAINER_IMPLEMENTATION_PRELOCK_BEFORE_TRAIN.json')
    for name,digest in implementation['code'].items():assert sha(W/name)==digest,name
    ready=read(W/'ALL4_RAW_RESIDUAL_PATCH_INPUTS_READY_NO_LABELS.json')['datasets'][args.dataset];supervision=read(W/'ALL4_RAW_POSTERIOR_FIT_ONLY_SUPERVISION_READY.json')['datasets'][args.dataset]['supervision'];basebind=read(W/'ALL4_FROZEN_NATIVE_BASELINE_READY_NO_LABELS.json')['datasets'][args.dataset]
    for b in (ready['index'],supervision,basebind):assert bind(R/b['path'])==b
    patches=np.load(R/ready['patches']['path'],mmap_mode='r',allow_pickle=False);assert patches.shape[1:]==(2,19,6,401) and (R/ready['patches']['path']).stat().st_size==ready['patches']['bytes']
    context=np.load(resolve(ready['frozen_context_features']['path']),mmap_mode='r',allow_pickle=False)
    with np.load(R/ready['index']['path'],allow_pickle=False) as f:index={k:f[k] for k in f.files}
    with np.load(R/supervision['path'],allow_pickle=False) as f:sup={k:f[k] for k in f.files}
    with np.load(R/basebind['path'],allow_pickle=False) as f:baseline=f['baseline'];assert np.array_equal(f['row_index'],index['row_index'])
    assert np.array_equal(index['row_index'],sup['row_index']) and not np.isfinite(sup['y'][sup['query_held']]).any() and not sup['negative'][sup['query_held']].any()
    assert not (set(sup['unit'][sup['fit']].tolist())&set(sup['unit'][sup['policy_cal']|sup['query_held']].tolist()))
    valid=index['candidate_valid']&np.isfinite(index['times']);known=np.isfinite(sup['y'])|sup['negative'];pools=[np.argwhere(sup['fit'][:,None]&known[:,ph,None]&valid[:,ph]) for ph in (0,1)];assert all(len(p)>0 for p in pools)
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/'FIT_START_LOCK.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,gpu_uuid=args.gpu_uuid,steps=2000,batch=128,model_sha256=sha(W/'model.py'),decoder_sha256=sha(W/'posterior_method.py'),trainer_sha256=sha(__file__),fit_supervision=supervision,input_patches=ready['patches'],query_held_labels_absent=True,CAL_TEST_EARLY_access=False))
    import torch
    from model import LocalResidualPosterior
    from posterior_method import fields,decode
    import policy
    seed=20261202+100*LIBS.index(args.dataset);torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np_rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=LocalResidualPosterior().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,foreach=False);state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();initial=state();digest=hashlib.sha256();sample_weight=1/np.maximum(valid.sum(-1),1);mean=sup['context_mean'];scale=sup['context_scale'];loss_history=[];started=time.monotonic();step=0
    def get_batch(row,ph,slot,augment=False):
        x=patches[row,ph,slot].astype(np.float32);c=np.clip((context[row,ph,slot].astype(np.float32)-mean)/scale,-8,8).astype(np.float32)
        if augment:
            angle=np_rng.uniform(0,2*np.pi,len(row)).astype(np.float32);sign=np_rng.choice(np.array([-1.,1.],np.float32),len(row));north=x[:,1].copy();east=x[:,2].copy();x[:,1]=np.cos(angle)[:,None]*north-np.sin(angle)[:,None]*east;x[:,2]=np.sin(angle)[:,None]*north+np.cos(angle)[:,None]*east;x[:,:3]=np.clip(x[:,:3]*sign[:,None,None],-12,12);digest.update(np.stack((row,ph,slot),-1).astype(np.int64).tobytes());digest.update(angle.tobytes());digest.update(sign.tobytes())
        if args.arm=='prob_only_wave_zero':x[:,:3]=0.
        return x,c
    try:
        model.train()
        for step in range(1,2001):
            ph=np.tile(np.arange(2),64);np_rng.shuffle(ph);row=np.empty(128,int);slot=np.empty(128,int)
            for phase in (0,1):
                mask=ph==phase;take=pools[phase][np_rng.integers(len(pools[phase]),size=int(mask.sum()))];row[mask]=take[:,0];slot[mask]=take[:,1]
            x,c=get_batch(row,ph,slot,True);delta=sup['y'][row,ph]-index['times'][row,ph,slot];positive=np.isfinite(delta)&(abs(delta)<=.5000001);target=np.zeros((128,102),np.float32);target[:,101]=1.;weight=sample_weight[row,ph].astype(np.float32)
            if positive.any():
                gauss=np.exp(-.5*((np.arange(-50,51)[None]/100-delta[positive,None])/.03)**2)*x[positive,5,150:251];total=gauss.sum(-1);target[positive,101]=0.;target[positive,:101]=(gauss/np.maximum(total[:,None],1e-20)).astype(np.float32);weight[positive]*=total>0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(torch.as_tensor(x,device='cuda'),torch.as_tensor(c,device='cuda'),torch.as_tensor(ph,device='cuda'))
            loss=(-(torch.as_tensor(target,device='cuda')*logit.float().log_softmax(-1)).sum(-1)*torch.as_tensor(weight,device='cuda')).sum()/max(float(weight.sum()),1e-12);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%25==0:guard()
            if step%200==0:
                loss_history.append(dict(step=step,loss=float(loss.detach())));print('RAW_RESIDUAL_TRAIN',args.dataset,args.arm,step,'loss',round(float(loss.detach()),5),'elapsed',round(time.monotonic()-started,2),flush=True)
        checkpoint=OUT/'STEP2000_MODEL.pt'
        with checkpoint.open('xb') as f:torch.save(dict(state=model.state_dict(),context_mean=torch.from_numpy(mean),context_scale=torch.from_numpy(scale),step=2000,model_source_sha256=sha(W/'model.py')),f)
        write(OUT/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json',dict(utc=now(),checkpoint=bind(checkpoint),steps=2000,optimizer_steps=2000,new_neural_fits=1,CAL_TEST_EARLY_access=False));model.eval().requires_grad_(False);frozen=state();selected=np.flatnonzero(sup['policy_cal']|sup['query_held']);localvalid=valid[selected];positions=np.argwhere(localvalid);prob=np.zeros((len(selected),2,19,102),np.float16);prob[:,:,:,101]=1.
        with torch.inference_mode():
            for start in range(0,len(positions),128):
                original=positions[start:start+128];real=len(original);batch=original if real==128 else np.concatenate((original,np.repeat(original[-1:],128-real,axis=0)));row=selected[batch[:,0]];ph=batch[:,1];slot=batch[:,2];x,c=get_batch(row,ph,slot)
                with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(torch.as_tensor(x,device='cuda'),torch.as_tensor(c,device='cuda'),torch.as_tensor(ph,device='cuda'))
                v=logit.float().softmax(-1).cpu().numpy().astype(np.float16);prob[tuple(original.T)]=v[:real]
                if start%12800==0:guard()
        support=patches[selected,:,:,5,150:251]>.5;f=fields(prob,index['times'][selected],localvalid,baseline[selected],support,index['duration'][selected]);cfg=policy.select(f,sup['y'][selected],sup['negative'][selected],sup['policy_cal'][selected]);primary=decode(f,cfg['parent_F1'],cfg['gamma'],True);secondary=decode(f,cfg['parent_F1'],cfg['gamma'],False);assert frozen==state()
        prediction=OUT/'POLICY_AND_QUERY_POSTERIOR_FIELDS_NO_LABELS.npz'
        with prediction.open('xb') as out:np.savez_compressed(out,row_index=index['row_index'][selected],unit=index['unit'][selected],policy_cal=sup['policy_cal'][selected],query_held=sup['query_held'][selected],baseline=baseline[selected],primary_keep_finite=primary,secondary_NULL_aware=secondary,probability=prob,coarse_times=index['times'][selected],candidate_valid=localvalid,offset_valid=support,duration=index['duration'][selected])
        result=dict(utc=now(),dataset=args.dataset,arm=args.arm,checkpoint=bind(checkpoint),prediction=bind(prediction),policy=cfg,steps=2000,optimizer_steps=2000,initial_model_hash=initial,training_sample_and_augmentation_hash=digest.hexdigest(),inference_batch=128,probability_storage='float16 then float64 residual band integration',weights_unchanged_after_freeze=True,model_source_sha256=sha(W/'model.py'),decoder_source_sha256=sha(W/'posterior_method.py'),trainer_source_sha256=sha(__file__),fit_rows=int(sup['fit'].sum()),policy_rows=int(sup['policy_cal'].sum()),query_held_rows=int(sup['query_held'].sum()),new_neural_fits=1,new_CPU_fits=0,new_threshold_pair_selections=1,new_threshold_parameter_selections=2,query_held_labels_read=False,CAL_TEST_EARLY_access=False,training_loss=loss_history,elapsed_s=time.monotonic()-started,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu_uuid=args.gpu_uuid)
        write(OUT/'MODEL_AND_TRAIN_POLICY_FROZEN.json',result);print('RAW_RESIDUAL_MODEL_AND_POLICY_FROZEN',args.dataset,args.arm,cfg['gamma'],'new_neural_fits',1,flush=True)
    except BaseException as error:
        if not (OUT/'FAILURE_PRESERVED.json').exists():write(OUT/'FAILURE_PRESERVED.json',dict(utc=now(),error=repr(error),last_step=step,full_fit_complete=(OUT/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json').exists(),query_held_labels_read=False,CAL_TEST_EARLY_access=False))
        if not (OUT/'FAILED_LAST_STATE.pt').exists():
            with (OUT/'FAILED_LAST_STATE.pt').open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=step),f)
        raise
if __name__=='__main__':run()
