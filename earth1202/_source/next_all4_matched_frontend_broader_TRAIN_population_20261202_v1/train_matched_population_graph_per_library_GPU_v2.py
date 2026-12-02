"""Fixed full-TRAIN H graph fit, followed only by label-free CAL representations."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,resource,shutil,subprocess,sys,time
F=Path(__file__).resolve().parent;R=F.parent;H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';M=R/'next_all4_grouped_CAL_candidate_stack_20261202_v1';C=R/'next_all4_grouped_CAL_margin_recalibration_20261202_v1'
sys.path[:0]=[str(F),str(P),str(H)]
import numpy as np
from keep_io import read,write,load,bind
from matched_graph_inputs_per_library_v2 import inputs,torch_batch
DS=('hinet','ncedc','scedc','instance')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=DS,required=True);p.add_argument('--arm',choices=('with_peers','zero_peer'),required=True);p.add_argument('--gpu-uuid',required=True);p.add_argument('--population',choices=('matched_small','broader'),required=True);args=p.parse_args()
    assert hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()=='ef6272d709b38fb2a5199ea329ac22b0c148808b0252626d0880760f11be3a17' and os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu_uuid
    free=lambda:int(subprocess.check_output(['nvidia-smi','--id='+args.gpu_uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())*2**20
    def guard():assert free()>=6*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(F).free>=80*2**30
    assert free()>=9*2**30 and read(F/(args.dataset+'_MATCHED_GRAPH_GPU_PREFLIGHT_NO_OPTIMIZER_STEP_v2.json'))['all_passed']
    assert read(F/(args.dataset+'_MATCHED_GRAPH_TRAINING_RELEASE_PER_LIBRARY_v2.json'))['raw_pair_dual_verified_and_graph_preflight_passed']
    lock=read(F/'MATCHED_COMBINED_PIPELINE_IMPLEMENTATION_PRELOCK_v3.json')
    for b in lock['code'].values():assert bind(R/b['path'])==b,b['path']
    entry=read(F/'fitting_inputs'/args.dataset/'FIXED_MATCHED_FIT_INPUTS_READY_NO_MODELS.json');data=inputs(args.dataset,args.population,'TRAIN');fit_mask=data['population_mask']
    sys.path.insert(0,str(R/'next_project_cold_outer_protection'));from checker import assert_train_rows_allowed
    assert_train_rows_allowed(args.dataset,data['row_index'],data['trace_id'],data['unit'],'fit')
    assert bind(R/entry['targets']['path'])==entry['targets'];sup=load(R/entry['targets']['path']);assert np.array_equal(sup['row_index'],data['row_index'])
    expected_mask=sup['matched_small_population'] if args.population=='matched_small' else sup['broader_population'];assert np.array_equal(expected_mask,fit_mask)
    known=(np.isfinite(sup['y'])|sup['negative'])&fit_mask[:,None];pools=[np.flatnonzero(known[:,ph]) for ph in (0,1)];steps=int(entry['graph_each_arm_matched_budget_steps']);folder=F/'graph_models'/args.population/args.dataset/args.arm;folder.mkdir(parents=True,exist_ok=False)
    write(folder/'FULL_GRAPH_FIT_STARTED.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,pid=os.getpid(),steps=steps,active_TRAIN_rows=int(fit_mask.sum()),observed_TRAIN_rows=len(data['row_index']),population=args.population,TRAIN_query_is_training_now=True,targets=entry['targets']))
    import torch
    from graph_model import CandidatePeerGraph
    torch.set_num_threads(2);torch.set_num_interop_threads(1);seed=20271202+100*DS.index(args.dataset);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.cuda.set_per_process_memory_fraction(3*2**30/torch.cuda.get_device_properties(0).total_memory)
    model=CandidatePeerGraph().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,foreach=False);state=lambda:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest();initial=state();digest=hashlib.sha256();start=time.monotonic();history=[];step=0
    try:
        for step in range(1,steps+1):
            phase=np.tile(np.arange(2),8);rng.shuffle(phase);row=np.empty(16,int)
            for ph in (0,1):
                mask=phase==ph;row[mask]=rng.choice(pools[ph],size=int(mask.sum()))
            digest.update(np.stack((row,phase),-1).astype(np.int64).tobytes());valid=data['candidate_valid'][row,phase];correct=np.isfinite(sup['y'][row,phase,None])&valid&(abs(data['coarse_times'][row,phase]-sup['y'][row,phase,None])<=.1000001);number=correct.sum(-1);target=np.zeros((16,20),np.float32);target[:,:19]=correct/np.maximum(number[:,None],1);target[:,19]=number==0;assert np.allclose(target.sum(-1),1.)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(*torch_batch(data,row,torch),no_peer=args.arm=='zero_peer')
            logit=out[torch.arange(16,device='cuda'),torch.as_tensor(phase,device='cuda')].float();t=torch.as_tensor(target,device='cuda');live=torch.as_tensor(valid,device='cuda');ce=-(t*logit.log_softmax(-1)).sum(-1).mean();bce=torch.nn.functional.binary_cross_entropy_with_logits(logit[:,:19],torch.as_tensor(correct.astype(np.float32),device='cuda'),reduction='none');loss=ce+.2*((bce*live).sum(-1)/live.sum(-1).clamp_min(1)).mean()
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            if step%25==0:guard()
            if step%1000==0 or step==steps:
                history.append(dict(step=step,loss=float(loss.detach())));print('FULL_GRAPH_TRAIN',args.dataset,args.arm,step,round(float(loss.detach()),5),round(time.monotonic()-start,1),flush=True)
        checkpoint=folder/'FIXED_TERMINAL_WEIGHTS.pt'
        with checkpoint.open('xb') as f:torch.save(dict(state=model.state_dict(),step=steps,source_sha256=bind(H/'graph_model.py')['sha256']),f)
        write(folder/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,optimizer_steps=steps,checkpoint=bind(checkpoint),new_neural_fits=1,new_CPU_fits=0,CAL_TEST_EARLY_labels_used=False,TRAIN_query_is_training_now=True))
        resume=folder/'RESUMABLE_OPTIMIZER_AND_RNG.pt'
        with resume.open('xb') as f:torch.save(dict(state=model.state_dict(),optimizer=optimizer.state_dict(),step=steps,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng_json=json.dumps(rng.bit_generator.state)),f)
        del data,sup;data=inputs(args.dataset,args.population,'CAL');n=len(data['row_index']);model.eval().requires_grad_(False);frozen=state();capture={}
        def hook(module,args):capture['hidden']=args[0]
        handle=model.score[0].register_forward_pre_hook(hook);quality=np.zeros((n,2,20),np.float16);hidden=np.zeros((n,2,19,48),np.float16)
        with torch.inference_mode():
            for startrow in range(0,n,16):
                row=np.arange(startrow,min(n,startrow+16));real=len(row);row=row if real==16 else np.r_[row,np.repeat(row[-1],16-real)]
                with torch.autocast('cuda',dtype=torch.bfloat16):out=model(*torch_batch(data,row,torch),no_peer=args.arm=='zero_peer')
                quality[startrow:startrow+real]=out.float().sigmoid().cpu().numpy().astype(np.float16)[:real];hidden[startrow:startrow+real]=capture['hidden'].float().cpu().numpy().astype(np.float16).reshape(16,2,19,48)[:real]
                if startrow%512==0:guard()
        handle.remove();assert state()==frozen
        base=load(C/'data'/args.dataset/f'{args.arm}_FROZEN_FEATURES_NO_LABELS.npz');assert np.array_equal(base['row_index'],data['row_index']) and np.array_equal(base['coarse_times'],data['coarse_times'],equal_nan=True)
        base['H_quality']=quality;base['child_quality']=quality;base['child_active']=np.bool_(False)
        outdir=F/'CAL_representations'/args.population/args.dataset/args.arm;outdir.mkdir(parents=True,exist_ok=False)
        basepath=outdir/'FROZEN_CANDIDATES_B_PARENT_AND_NEW_H_NO_LABELS.npz'
        with basepath.open('xb') as f:np.savez_compressed(f,**base,hidden=hidden)
        sys.path.insert(0,str(M));from meta_features import build
        x=build(data['node'].reshape(n,2,19,179),hidden,base,data['duration']);xpath=outdir/'OBSERVABLE_CANDIDATE239_FLOAT16.npy'
        with xpath.open('xb') as f:np.save(f,x,allow_pickle=False)
        write(folder/'FULL_GRAPH_AND_CAL_REPRESENTATIONS_FROZEN.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,population=args.population,checkpoint=bind(checkpoint),resume=bind(resume),features=bind(xpath),observable_base=bind(basepath),feature_shape=list(x.shape),initial_model_hash=initial,training_sample_hash=digest.hexdigest(),steps=steps,full_TRAIN_only_targets=True,old_TRAIN_query_not_held_after_promotion=True,terminal_weights_not_selected_on_CAL=True,CAL_phase_targets_read=False,new_neural_fits=1,new_CPU_model_fits=0,new_threshold_selections=0,loss_history=history,elapsed_seconds=time.monotonic()-start,peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,TEST_EARLY_access=False))
        print('FULL_GRAPH_AND_CAL_REPRESENTATIONS_FROZEN',args.dataset,args.arm,flush=True)
    except BaseException as error:
        write(folder/'FAILURE_PRESERVED.json',dict(utc=now(),error=repr(error),step=step,fit_completed=(folder/'NEURAL_FIT_COMPLETE_WEIGHTS_ONLY.json').exists()))
        raise
if __name__=='__main__':run()
