"""Exactly one final HGB fit for an already-selected TRAIN weight configuration."""
from pathlib import Path
import argparse,datetime,os,sys,time,resource,shutil,numpy as np,joblib
N=Path(__file__).resolve().parent;R=N.parent;M=R/'next_all4_grouped_CAL_candidate_stack_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';J=R/'next_observable_M06_portable_inference_20261202_v1'
sys.path[:0]=[str(M),str(P),str(J/'lib')]
from keep_io import read,write,load,bind
from meta_stack_method import target_arrays,probability,select,predict
from fit_KEEP_CPU import export
from frozen_forest import FrozenForest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
DS=('hinet','ncedc','scedc','instance')
def run():
 parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=DS,required=True);parser.add_argument('--arm',choices=('with_peers','zero_peer'),required=True);args=parser.parse_args()
 assert 'torch' not in sys.modules and read(N/'FINAL_CPU_CODE_AND_ALL4_INPUTS_DUAL_VERIFIED_BEFORE_FIT.json')['both_hosts_verified']
 lock=read(N/'FINAL_CPU_IMPLEMENTATION_PRELOCK_BEFORE_FITS.json')
 for b in lock['code'].values():assert bind(R/b['path'])==b
 plan=read(N/'ALL4_SELECTED_FINAL_WEIGHT_CONFIGS_AND_CAL_ROLES_PRELOCK.json');entry=plan['datasets'][args.dataset];feature=entry['arms'][args.arm]['feature'];assert entry['family']!='M239' and entry['arms'][args.arm]['reused_final_record'] is None
 resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30));assert shutil.disk_usage(N).free>=80*2**30
 ref=entry['supervision'];assert bind(R/ref['path'])==ref and bind(R/feature['features']['path'])==feature['features'] and bind(R/feature['observable_base']['path'])==feature['observable_base']
 sup=load(R/ref['path']);a=load(R/feature['observable_base']['path']);x=np.load(R/feature['features']['path'],mmap_mode='r',allow_pickle=False);fit=sup['fit'];policy=sup['policy_cal'];assert not sup['outer_held'].any() and not(fit&policy).any() and np.array_equal(a['trace_id'],sup['trace_id'])
 training,target,weight,audit=target_arrays(x,a,sup['y'],sup['negative'],fit);assert training.shape[1]==239 and audit==entry['arms'][args.arm]['target_audit']
 params=dict(max_iter=120,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=10.,learning_rate=.05,early_stopping=False,random_state=20261202+100*DS.index(args.dataset)+3)
 folder=N/'final_models'/args.dataset/args.arm;folder.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 write(folder/'MODEL_FIT_STARTED.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=args.dataset,arm=args.arm,fold='final',family=entry['family'],pid=os.getpid(),parameters=params,supervision=ref,features=feature['features']))
 with threadpool_limits(limits=2):
  model=HistGradientBoostingClassifier(**params);model.fit(training,target,sample_weight=weight)
  write(folder/'MODEL_FIT_COMPLETE.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=args.dataset,arm=args.arm,fold='final',family=entry['family'],new_CPU_model_fits=1,new_neural_fits=0,new_source_fits=0,parameters=params,target_audit=audit,CAL_used_as_fit_supervision=True,TEST_EARLY_access=False,fit_wall_seconds=time.monotonic()-start))
  path=folder/'MODEL.joblib'
  with path.open('xb') as f:joblib.dump(model,f,compress=3)
  forest=folder/'FROZEN_FOREST.npz';train_error=export(model,forest,training);valid=a['candidate_valid']&np.isfinite(a['coarse_times']);score=probability(model,x,valid)
  at=np.argwhere(valid)[:256];probe=np.asarray(x[at[:,0],at[:,1],at[:,2]],np.float32);error=float(abs(FrozenForest(forest).probability(probe)-model.predict_proba(probe)[:,1]).max());assert error<=1e-12
  cfg=select(a,score,sup['y'],sup['negative'],policy);pred=predict(a,score,cfg)
 assert not(np.isfinite(a['parent_B'])&~np.isfinite(pred)).any()
 field=folder/'CAL_CORRECTNESS_FIELDS_NO_LABELS.npz'
 with field.open('xb') as f:np.savez_compressed(f,trace_id=a['trace_id'],row_index=a['row_index'],correctness_probability=score,predicted_time=pred,parent_B=a['parent_B'],native=a['native'])
 record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=args.dataset,arm=args.arm,fold='final',family=entry['family'],model=bind(path),forest=bind(forest),policy=cfg,fields=bind(field),supervision=ref,features=feature['features'],target_audit=audit,fit_rows=int(fit.sum()),policy_rows=int(policy.sum()),outer_held_rows=0,new_CPU_model_fits=1,new_neural_fits=0,new_source_fits=0,new_threshold_pair_selections=1,new_parameter_selections=2,forest_train_export_error=train_error,forest_forward_probe_error=error,CAL_explicit_fit_and_policy_supervision=True,TEST_EARLY_access=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
 write(folder/'MODEL_AND_POLICY_FROZEN.json',record);assert 'torch' not in sys.modules
 print('SELECTED_FINAL_CPU_MODEL_FROZEN',args.dataset,args.arm,entry['family'],cfg['gamma'],flush=True)
if __name__=='__main__':run()
