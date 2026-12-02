"""One fixed full-TRAIN raw posterior refit; all manual arrivals are targets only."""
from pathlib import Path
import argparse,datetime,hashlib,json,mmap,os,resource,shutil,subprocess,sys,time
F=Path(__file__).resolve().parent;R=F.parent;W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path[:0]=[str(P)]
import numpy as np
from keep_io import read,write,load,bind
DS=('hinet','ncedc','scedc','instance')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=DS,required=True);parser.add_argument('--gpu-uuid',required=True);parser.add_argument('--population',choices=('matched_small','broader'),required=True);args=parser.parse_args()
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid
    free=lambda:int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip())*2**20
    def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(F).free>=80*2**30
    assert free()>=9*2**30 and read(F/(args.dataset+'_MATCHED_RAW_GPU_PREFLIGHT_NO_OPTIMIZER_STEP_v2.json'))['all_passed']
    assert read(F/(args.dataset+'_MATCHED_TRAIN_FITTING_RELEASE_PER_LIBRARY_v2.json'))['dataset_ready_and_inputs_dual_verified']
    lock=read(F/'MATCHED_RAW_PER_LIBRARY_IMPLEMENTATION_PRELOCK_BEFORE_GPU_FITTING_v2.json')
    for b in lock['code'].values():assert bind(R/b['path'])==b,b['path']
    entry=read(F/'fitting_inputs'/args.dataset/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json')
    index=load(R/entry['index']['path']);sup=load(R/entry['targets']['path']);assert bind(R/entry['targets']['path'])==entry['targets'] and np.array_equal(index['row_index'],sup['row_index'])
    stats=load(R/entry['normalization']['path']);sup.update(stats);fit_mask=sup['matched_small_population'] if args.population=='matched_small' else sup['broader_population'];sup['fit_all_TRAIN']=fit_mask
    patches=np.load(R/entry['patches']['path'],mmap_mode='r',allow_pickle=False);context=np.load(Path(entry['context']['path']),mmap_mode='r',allow_pickle=False);assert patches.shape[1:]==(2,19,6,401) and patches.shape[0]==len(index['row_index'])
    known=(np.isfinite(sup['y'])|sup['negative'])&fit_mask[:,None];valid=index['candidate_valid']&np.isfinite(index['times']);pools=[np.argwhere(valid[:,ph]&known[:,ph,None]) for ph in (0,1)];steps=int(entry['raw_matched_budget_steps'])
    folder=F/'raw_models'/args.dataset/args.population;folder.mkdir(parents=True,exist_ok=False)
    write(folder/'RAW_FULL_TRAIN_FIT_STARTED.json',dict(utc=now(),dataset=args.dataset,pid=os.getpid(),steps=steps,active_TRAIN_rows=int(fit_mask.sum()),observed_TRAIN_rows=len(index['row_index']),population=args.population,GPU=args.gpu_uuid,TRAIN_query_promoted_not_held=True,new_NN_completed=0))
    import torch
    sys.path.insert(0,str(W));from model import LocalResidualPosterior
    torch.set_num_threads(2);torch.set_num_interop_threads(1);seed=20261202+100*DS.index(args.dataset);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=LocalResidualPosterior().cuda();initial_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,foreach=False);sample_weight=1/np.maximum(valid.sum(-1),1);digest=hashlib.sha256();start=time.monotonic();history=[];step=0
    try:
        model.train()
        for step in range(1,steps+1):
            phase=np.tile(np.arange(2),64);rng.shuffle(phase);row=np.empty(128,int);slot=np.empty(128,int)
            for ph in (0,1):
                mask=phase==ph;at=pools[ph][rng.integers(len(pools[ph]),size=int(mask.sum()))];row[mask]=at[:,0];slot[mask]=at[:,1]
            x=patches[row,phase,slot].astype(np.float32);ctx=np.clip((context[row,phase,slot].astype(np.float32)-sup['context_mean'])/sup['context_scale'],-8,8).astype(np.float32)
            angle=rng.uniform(0,2*np.pi,len(row)).astype(np.float32);sign=rng.choice(np.array([-1.,1.],np.float32),len(row));north=x[:,1].copy();east=x[:,2].copy()
            x[:,1]=np.cos(angle)[:,None]*north-np.sin(angle)[:,None]*east;x[:,2]=np.sin(angle)[:,None]*north+np.cos(angle)[:,None]*east;x[:,:3]=np.clip(x[:,:3]*sign[:,None,None],-12,12)
            digest.update(np.stack((row,phase,slot),-1).astype(np.int64).tobytes());digest.update(angle.tobytes());digest.update(sign.tobytes())
            delta=sup['y'][row,phase]-index['times'][row,phase,slot];positive=np.isfinite(delta)&(abs(delta)<=.5000001);target=np.zeros((128,102),np.float32);target[:,101]=1.;weight=sample_weight[row,phase].astype(np.float32)
            if positive.any():
                gauss=np.exp(-.5*((np.arange(-50,51)[None]/100-delta[positive,None])/.03)**2)*x[positive,5,150:251];total=gauss.sum(-1);target[positive,101]=0.;target[positive,:101]=(gauss/np.maximum(total[:,None],1e-20)).astype(np.float32);weight[positive]*=total>0
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(torch.as_tensor(x,device='cuda'),torch.as_tensor(ctx,device='cuda'),torch.as_tensor(phase,device='cuda'))
            loss=(-(torch.as_tensor(target,device='cuda')*logit.float().log_softmax(-1)).sum(-1)*torch.as_tensor(weight,device='cuda')).sum()/max(float(weight.sum()),1e-12)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%25==0:patches._mmap.madvise(mmap.MADV_DONTNEED);guard()
            if step%1000==0 or step==steps:
                history.append(dict(step=step,loss=float(loss.detach())));print('FULLTRAIN_RAW',args.dataset,step,round(float(loss.detach()),5),round(time.monotonic()-start,1),flush=True)
        checkpoint=folder/'FIXED_TERMINAL_WEIGHTS.pt'
        with checkpoint.open('xb') as f:torch.save(dict(state=model.state_dict(),context_mean=torch.from_numpy(sup['context_mean']),context_scale=torch.from_numpy(sup['context_scale']),step=steps,model_source_sha256=bind(W/'model.py')['sha256']),f)
        write(folder/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json',dict(utc=now(),dataset=args.dataset,new_neural_fits=1,optimizer_steps=steps,checkpoint=bind(checkpoint),full_TRAIN_target_binding=entry['targets'],TRAIN_query_is_training_now=True,CAL_TEST_EARLY_labels_used=False))
        resume=folder/'RESUMABLE_OPTIMIZER_AND_RNG.pt'
        with resume.open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=steps,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng_json=json.dumps(rng.bit_generator.state)),f)
        write(folder/'FULL_RAW_WEIGHTS_AND_RESUME_FROZEN.json',dict(utc=now(),dataset=args.dataset,checkpoint=bind(checkpoint),resume=bind(resume),steps=steps,sampling_and_augmentation_hash=digest.hexdigest(),loss_history=history,all_clean_TRAIN_rows=int(sup['fit_all_TRAIN'].sum()),phase_candidate_pool_sizes=[len(v) for v in pools],mean_scale_shared_from_matched_small_TRAIN=True,initial_model_hash=initial_hash,population=args.population,new_neural_fits=1,new_threshold_selections=0,no_CAL_checkpoint_selection=True,elapsed_seconds=time.monotonic()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,CAL_TEST_EARLY_access=False))
        print('FULLTRAIN_RAW_FIXED_WEIGHTS_FROZEN',args.dataset,steps,flush=True)
    except BaseException as error:
        write(folder/'FAILURE_PRESERVED.json',dict(utc=now(),error=repr(error),step=step,fit_completed=(folder/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json').exists()))
        raise
if __name__=='__main__':run()
