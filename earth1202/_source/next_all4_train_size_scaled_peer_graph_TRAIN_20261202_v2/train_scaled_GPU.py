"""One size-scaled trajectory; freeze all snapshots before policy calibration."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,subprocess,sys,time
import numpy as np
B=Path(__file__).resolve().parent;R=B.parent;H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';sys.path.insert(0,str(H))
from graph_inputs import inputs,torch_batch,read,write,load,bind
from scaled_policy import choose,predict
LIBS=('hinet','ncedc','scedc','instance');parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=('ncedc','scedc'),required=True);parser.add_argument('--arm',choices=('with_peers','zero_peer'),required=True);parser.add_argument('--gpu-uuid',required=True);args=parser.parse_args();OUT=B/'trajectories'/args.dataset/args.arm
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def free():return int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip())*2**20
def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(B).free>=80*2**30
def run():
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid and free()>=9*2**30
    lock=read(B/'SCALED_IMPLEMENTATION_PRELOCK_BEFORE_FIT.json')
    for binding in lock['code'].values():assert bind(R/binding['path'])==binding,binding['path']
    assert read(B/'INPUTS_READY_DUAL_HOST_BEFORE_FIT.json')['both_hosts_verified']
    assert read(B/'SCALED_ENGINEERING_PREFLIGHT_NO_FIT.json')['all_passed']
    budget=read(B/'TRAIN_SIZE_AND_FROZEN_STEP_BUDGETS.json')['datasets'][args.dataset];checkpoints=budget['checkpoint_steps'];maximum=budget['max_steps'];assert maximum>2000
    a=inputs(args.dataset);sup=load(W/'data'/args.dataset/'FIT_AND_POLICY_ONLY_SUPERVISION_NO_HELD_PHASES.npz');assert np.array_equal(sup['row_index'],a['row_index']);assert np.isnan(sup['y'][sup['query_held']]).all() and not sup['negative'][sup['query_held']].any()
    for role in ('fit','policy_cal','query_held'):assert np.array_equal(sup[role],a['metadata'][role])
    for x,y in (('fit','policy_cal'),('fit','query_held'),('policy_cal','query_held')):assert not(set(a['unit'][sup[x]])&set(a['unit'][sup[y]]))
    known=np.isfinite(sup['y'])|sup['negative'];pools=[np.flatnonzero(sup['fit']&known[:,ph]) for ph in (0,1)];assert list(map(len,pools))==[budget['fit_known_phase_rows'][ph] for ph in ('P','S')]
    old_record=read(H/'ALL8_GRAPH_MODELS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json')['datasets'][args.dataset][args.arm];old_fields=load(R/old_record['prediction']['path']);selected=np.flatnonzero(sup['policy_cal']|sup['query_held']);assert np.array_equal(old_fields['row_index'],a['row_index'][selected]);parent=old_fields['primary_keep_finite'];native=a['baseline'][selected]
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/'FIT_START_LOCK.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,gpu_uuid=args.gpu_uuid,max_steps=maximum,checkpoint_steps=checkpoints,prelock=bind(B/'SCALED_IMPLEMENTATION_PRELOCK_BEFORE_FIT.json'),parent_fields=old_record['prediction'],query_held_phase_values_absent=True,CAL_TEST_EARLY_access=False))
    import torch
    from graph_model import CandidatePeerGraph
    torch.set_num_threads(2);torch.set_num_interop_threads(1);seed=20271202+100*LIBS.index(args.dataset);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=CandidatePeerGraph().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,foreach=False);state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();initial=state();assert initial==old_record['initial_model_hash'];digest=hashlib.sha256();draws=np.zeros((maximum,16,2),np.int64);history=[];snapshots={};parity=None;step=0;started=time.monotonic();no_peer=args.arm=='zero_peer'
    try:
        model.train()
        for step in range(1,maximum+1):
            phase=np.tile(np.arange(2),8);rng.shuffle(phase);row=np.empty(16,int)
            for ph in (0,1):
                mask=phase==ph;row[mask]=rng.choice(pools[ph],size=int(mask.sum()))
            draws[step-1]=np.stack((row,phase),-1);digest.update(draws[step-1].tobytes());valid=a['candidate_valid'][row,phase]&np.isfinite(a['coarse_times'][row,phase]);positive=np.isfinite(sup['y'][row,phase]);correct=positive[:,None]&valid&(abs(a['coarse_times'][row,phase]-sup['y'][row,phase,None])<=.1000001);number=correct.sum(-1);target=np.zeros((16,20),np.float32);target[:,:19]=correct/np.maximum(number[:,None],1);target[:,19]=number==0;assert np.allclose(target.sum(-1),1.)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(*torch_batch(a,row,torch),no_peer=no_peer)
            logit=out[torch.arange(16,device='cuda'),torch.as_tensor(phase,device='cuda')].float();live=torch.as_tensor(valid,device='cuda');ce=-(torch.as_tensor(target,device='cuda')*logit.log_softmax(-1)).sum(-1).mean();bce=torch.nn.functional.binary_cross_entropy_with_logits(logit[:,:19],torch.as_tensor(correct.astype(np.float32),device='cuda'),reduction='none');bce=((bce*live).sum(-1)/live.sum(-1).clamp_min(1)).mean();loss=ce+.2*bce
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%25==0:guard()
            if step%200==0:history.append(dict(step=step,loss=float(loss.detach()),listwise=float(ce.detach()),pointwise=float(bce.detach())));print('SCALED_TRAIN',args.dataset,args.arm,step,maximum,round(float(loss.detach()),5),flush=True)
            if step in checkpoints:
                inference=OUT/f'INFERENCE_STEP_{step}.pt';resume=OUT/f'RESUMABLE_STEP_{step}.pt'
                with inference.open('xb') as f:torch.save(dict(state=model.state_dict(),step=step,source_sha256=bind(H/'graph_model.py')['sha256']),f)
                with resume.open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=step,numpy_rng_state=rng.bit_generator.state,torch_rng_state=torch.get_rng_state(),cuda_rng_state_all=torch.cuda.get_rng_state_all(),sampling_prefix=torch.from_numpy(draws[:step].copy()),sampling_sha256=digest.hexdigest(),initial_model_hash=initial),f)
                snapshots[step]=dict(checkpoint=bind(inference),resume_state=bind(resume),state_hash=state(),sampling_hash=digest.hexdigest())
                if step==2000:
                    old=torch.load(R/old_record['checkpoint']['path'],map_location='cpu',weights_only=True)['state'];different={k:float((v.detach().cpu()-old[k]).abs().max()) for k,v in model.state_dict().items() if not torch.equal(v.detach().cpu(),old[k])};parity=dict(initial_weights_exact=True,sampling_exact=digest.hexdigest()==old_record['training_sample_hash'],weights_bitwise_exact=not different,max_abs_difference=max(different.values(),default=0.),different_tensors=different,comparison_step=2000);write(OUT/'STEP2000_NUMERICAL_CONTROL_PRESERVED.json',parity);assert parity['sampling_exact']
                print('SCALED_CHECKPOINT_FROZEN',args.dataset,args.arm,step,flush=True)
        write(OUT/'NEURAL_TRAJECTORY_COMPLETE_WEIGHTS_ONLY.json',dict(utc=now(),optimizer_steps=maximum,snapshots={str(k):v for k,v in snapshots.items()},new_neural_fits=1,new_CPU_fits=0,policy_labels_not_yet_read_for_selection=True,query_held_labels_read=False,CAL_TEST_EARLY_access=False))
        scores={};model.eval().requires_grad_(False)
        for checkpoint_step,entry in snapshots.items():
            if checkpoint_step<=2000:continue
            model.load_state_dict(torch.load(R/entry['checkpoint']['path'],map_location='cpu',weights_only=True)['state']);before=state();score=np.zeros((len(selected),2,20),np.float16)
            with torch.inference_mode():
                for start in range(0,len(selected),16):
                    original=selected[start:start+16];real=len(original);row=original if real==16 else np.r_[original,np.repeat(original[-1],16-real)]
                    with torch.autocast('cuda',dtype=torch.bfloat16):logit=model(*torch_batch(a,row,torch),no_peer=no_peer)
                    score[start:start+real]=logit.float().sigmoid().cpu().numpy().astype(np.float16)[:real]
                    if start%512==0:guard()
            assert state()==before;scores[checkpoint_step]=score
        cfg=choose(scores,a['coarse_times'][selected],a['candidate_valid'][selected],parent,native,sup['y'][selected],sup['negative'][selected],sup['policy_cal'][selected]);prediction=OUT/'POLICY_AND_QUERY_SCALED_FIELDS_NO_LABELS.npz';pred=predict(scores,a['coarse_times'][selected],a['candidate_valid'][selected],parent,cfg)
        arrays=dict(row_index=a['row_index'][selected],unit=a['unit'][selected],policy_cal=sup['policy_cal'][selected],query_held=sup['query_held'][selected],baseline=parent,native_baseline=native,primary_keep_finite=pred,coarse_times=a['coarse_times'][selected],candidate_valid=a['candidate_valid'][selected],duration=a['duration'][selected])
        arrays.update({f'quality_step_{n}':v for n,v in scores.items()})
        with prediction.open('xb') as f:np.savez_compressed(f,**arrays)
        selected_checkpoint=old_record['checkpoint'] if cfg['identity'] else snapshots[cfg['selected_step']]['checkpoint']
        write(OUT/'TRAJECTORY_AND_TRAIN_POLICY_FROZEN.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,checkpoint=selected_checkpoint,selected_from_original_parent=cfg['identity'],parent=old_record,policy=cfg,prediction=bind(prediction),snapshots={str(k):v for k,v in snapshots.items()},max_steps=maximum,optimizer_steps=maximum,initial_model_hash=initial,training_sample_hash=digest.hexdigest(),numerical_control_2000=parity,new_neural_fits=1,new_CPU_fits=0,new_threshold_triplet_selections=1,new_threshold_parameters=3,query_held_labels_read=False,CAL_TEST_EARLY_access=False,training_loss=history,elapsed_s=time.monotonic()-started,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,gpu_uuid=args.gpu_uuid))
        print('SCALED_TRAJECTORY_POLICY_COMPLETE',args.dataset,args.arm,cfg,'NEW_NN_FIT',1,flush=True)
    except BaseException as error:
        write(OUT/'FAILURE_PRESERVED.json',dict(utc=now(),error=repr(error),last_step=step,max_steps=maximum,trajectory_complete=(OUT/'NEURAL_TRAJECTORY_COMPLETE_WEIGHTS_ONLY.json').exists(),query_held_labels_read=False,CAL_TEST_EARLY_access=False))
        with (OUT/'FAILED_LAST_STATE.pt').open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=step,numpy_rng_state=rng.bit_generator.state,torch_rng_state=torch.get_rng_state(),cuda_rng_state_all=torch.cuda.get_rng_state_all(),sampling_prefix=torch.from_numpy(draws[:step].copy())),f)
        raise
if __name__=='__main__':run()
