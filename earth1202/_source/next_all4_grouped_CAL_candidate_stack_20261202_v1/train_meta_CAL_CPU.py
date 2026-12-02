"""One actual HGB fit per explicitly disjoint CAL role packet."""
from pathlib import Path
import argparse,datetime,hashlib,os,resource,shutil,sys,time
M=Path(__file__).resolve().parent;R=M.parent;P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';J=R/'next_observable_M06_portable_inference_20261202_v1'
sys.path[:0]=[str(M),str(P),str(J/'lib')]
import joblib,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from keep_io import read,write,load,bind
from fit_KEEP_CPU import export
from frozen_forest import FrozenForest
from meta_stack_method import target_arrays,probability,select,predict
DS=('hinet','ncedc','scedc','instance')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def guard():
    assert 'torch' not in sys.modules
    assert shutil.disk_usage(M).free>=80*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30
def run():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=DS,required=True);parser.add_argument('--arm',choices=('with_peers','zero_peer'),required=True);parser.add_argument('--fold',choices=('0','1','2','final'),required=True);args=parser.parse_args()
    guard();resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30))
    lock=read(M/'CAL_META_IMPLEMENTATION_PRELOCK_BEFORE_MODEL_FIT.json')
    for item in lock['code'].values():assert bind(R/item['path'])==item,item['path']
    assert read(M/'META_ENGINEERING_PREFLIGHT_NO_FIT.json')['all_passed']
    ready=read(M/'ALL4_CAL_META_INPUTS_AND_ISOLATED_SUPERVISION_READY.json');entry=ready['datasets'][args.dataset];feature=entry['features'][args.arm]
    if args.fold=='final':
        gate=read(M/'ALL4_GROUPED_CAL_META_OOF_DEVELOPMENT_RESULTS.json');assert gate['proceed_to_fit_single_final_allCAL_heads']
        final=read(M/'ALL4_FINAL_CAL_ROLE_PACKETS_READY_BEFORE_FINAL_FITS.json');sup_binding=final['datasets'][args.dataset]['supervision'];folder=M/'final_models'/args.dataset/args.arm
    else:
        sup_binding=entry['folds'][args.fold]['supervision'];folder=M/'outer_models'/args.dataset/args.arm/f'fold{args.fold}'
    assert bind(R/feature['features']['path'])==feature['features'] and bind(R/feature['observable_base']['path'])==feature['observable_base'] and bind(R/sup_binding['path'])==sup_binding
    x=np.load(R/feature['features']['path'],mmap_mode='r',allow_pickle=False);a=load(R/feature['observable_base']['path']);sup=load(R/sup_binding['path'])
    assert np.array_equal(sup['trace_id'],a['trace_id']) and x.shape==tuple(feature['shape']) and x.dtype==np.float16
    fit=sup['fit'];policy=sup['policy_cal'];held=sup['outer_held']
    assert fit.any() and policy.any() and not(fit&policy).any() and not((fit|policy)&held).any()
    assert not((fit|policy)&~sup['strict']).any() and np.isnan(sup['y'][held]).all() and not sup['negative'][held].any()
    for left,right in ((fit,policy),(fit,held),(policy,held)):assert not(set(sup['component'][left])&set(sup['component'][right]))
    training,target,weight,target_audit=target_arrays(x,a,sup['y'],sup['negative'],fit);assert training.shape[1]==239 and np.isfinite(training).all()
    params=dict(max_iter=120,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=20261202+100*DS.index(args.dataset)+(3 if args.fold=='final' else int(args.fold)))
    folder.mkdir(parents=True,exist_ok=False);write(folder/'MODEL_FIT_STARTED.json',dict(utc=now(),pid=os.getpid(),dataset=args.dataset,arm=args.arm,fold=args.fold,parameters=params,features=feature['features'],supervision=sup_binding,target_audit=target_audit,fit_rows=int(fit.sum()),policy_rows=int(policy.sum()),outer_held_rows=int(held.sum()),new_CPU_model_fits=0))
    begin=time.monotonic()
    with threadpool_limits(limits=2):
        model=HistGradientBoostingClassifier(**params);model.fit(training,target,sample_weight=weight)
        # Count this fit immediately, even if later export/policy/serialization fails.
        write(folder/'MODEL_FIT_COMPLETE.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,fold=args.fold,new_CPU_model_fits=1,new_neural_fits=0,parameters=params,target_audit=target_audit,fit_wall_seconds=time.monotonic()-begin,held_phase_targets_absent=True,CAL_used_as_fit_supervision=True,TEST_EARLY_access=False))
        path=folder/'MODEL.joblib'
        with path.open('xb') as f:joblib.dump(model,f,compress=3)
        forest=folder/'FROZEN_FOREST.npz';train_error=export(model,forest,training)
        valid=a['candidate_valid']&np.isfinite(a['coarse_times']);score=probability(model,x,valid);guard()
        probe=np.argwhere(valid&held[:,None,None])[:128]
        if not len(probe):probe=np.argwhere(valid)[:128]
        z=np.asarray(x[probe[:,0],probe[:,1],probe[:,2]],np.float32)
        held_error=float(abs(FrozenForest(forest).probability(z)-model.predict_proba(z)[:,1]).max());assert held_error<=1e-12
        cfg=select(a,score,sup['y'],sup['negative'],policy);pred=predict(a,score,cfg)
    assert not(np.isfinite(a['parent_B'])&~np.isfinite(pred)).any()
    scorepath=folder/'CAL_CORRECTNESS_FIELDS_NO_LABELS.npz'
    with scorepath.open('xb') as f:np.savez_compressed(f,trace_id=a['trace_id'],row_index=a['row_index'],correctness_probability=score,predicted_time=pred,parent_B=a['parent_B'],native=a['native'],outer_held=held,fold=sup['fold'])
    heldpath=folder/'FROZEN_OUTER_HELD_PREDICTIONS_NO_LABELS.npz'
    with heldpath.open('xb') as f:np.savez_compressed(f,trace_id=a['trace_id'][held],row_index=a['row_index'][held],primary=pred[held],parent_B=a['parent_B'][held],native=a['native'][held])
    write(folder/'MODEL_AND_POLICY_FROZEN.json',dict(utc=now(),dataset=args.dataset,arm=args.arm,fold=args.fold,model=bind(path),forest=bind(forest),policy=cfg,fields=bind(scorepath),outer_prediction=bind(heldpath),supervision=sup_binding,features=feature['features'],target_audit=target_audit,fit_rows=int(fit.sum()),policy_rows=int(policy.sum()),outer_held_rows=int(held.sum()),forest_train_export_error=train_error,forest_outer_probe_error=held_error,CPU_threads=2,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,new_CPU_model_fits=1,new_neural_fits=0,new_source_fits=0,new_threshold_pair_selections=1,new_parameter_selections=2,outer_held_targets_masked=True,CAL_explicit_fit_and_policy_supervision=True,TEST_EARLY_access=False,inference_current_source_values=False))
    print('CAL_META_MODEL_AND_POLICY_FROZEN',args.dataset,args.arm,args.fold,'GAMMA',cfg['gamma'],'FIT_SECONDS',round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':run()
