"""Frozen out-of-TRAIN CAL representations and component-disjoint fit/policy/held."""
from pathlib import Path
import datetime,hashlib,resource,shutil,sys,numpy as np
M=Path(__file__).resolve().parent;R=M.parent;C=R/'next_all4_grouped_CAL_margin_recalibration_20261202_v1';B=R/'next_all4_train_size_scaled_peer_graph_TRAIN_20261202_v2';K=R/'next_all4_pairwise_pick_gain_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path[:0]=[str(B),str(P)]
from source_free_CAL_inputs import cal_inputs
from keep_io import read,write,load,bind
from meta_features import build,AUX_NAMES
def save(path,**a):
    with path.open('xb') as f:np.savez_compressed(f,**a)
def guard():assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<8*2**30 and shutil.disk_usage(M).free>=80*2**30
def run():
    assert 'torch' not in sys.modules and (M/'CAL_META_STACK_PROTOCOL_BEFORE_MODEL_FITTING.json').exists();source=read(C/'ALL4_CAL_FOLD_SUPERVISION_AND_FROZEN_INPUTS_READY.json');records={};total=0
    for ds,entry in source['datasets'].items():
        guard();raw=cal_inputs(ds);metadata=load(R/entry['metadata']['path']);assert np.array_equal(raw['trace_id'],metadata['trace_id']);folder=M/'data'/ds;folder.mkdir(parents=True,exist_ok=False);feature_bindings={}
        for arm,reference in entry['features'].items():
            a=load(R/reference['path']);hidden_path=K/'CAL_frozen_graph_hidden'/f'{ds}_{arm}_FROZEN_HIDDEN48_NO_LABELS.npz';h=load(hidden_path,('trace_id','coarse_times','hidden'));assert np.array_equal(h['trace_id'],a['trace_id']) and np.array_equal(h['coarse_times'],a['coarse_times'],equal_nan=True);x=build(raw['node'],h['hidden'],a,raw['duration']);path=folder/f'{arm}_OBSERVABLE_CANDIDATE239_FLOAT16.npy'
            with path.open('xb') as f:np.save(f,x,allow_pickle=False)
            total+=path.stat().st_size;assert total<=512*2**20;feature_bindings[arm]=dict(features=bind(path),observable_base=reference,H_hidden48=bind(hidden_path),shape=list(x.shape));del x,h
        split=np.asarray([int(hashlib.sha256(f'CAL-meta-fit-policy/v1/{ds}/{u}'.encode()).hexdigest()[:16],16)%10<3 for u in metadata['component']]);folds={}
        for f,ref in entry['fold_supervision'].items():
            sup=load(R/ref['path']);fit=sup['fit']&~split;policy=sup['fit']&split;held=sup['held'];assert fit.any() and policy.any() and not(fit&policy).any() and not((fit|policy)&held).any();assert np.isnan(sup['y'][held]).all() and not sup['negative'][held].any()
            for left,right in ((fit,policy),(fit,held),(policy,held)):assert not(set(metadata['component'][left])&set(metadata['component'][right]))
            path=folder/f'FOLD{f}_CAL_FIT_POLICY_OUTER_HELD_TARGETS_MASKED.npz';save(path,trace_id=metadata['trace_id'],y=sup['y'],negative=sup['negative'],fit=fit,policy_cal=policy,outer_held=held,strict=metadata['strict'],component=metadata['component'],fold=metadata['fold']);folds[f]=dict(supervision=bind(path),fit_rows=int(fit.sum()),policy_rows=int(policy.sum()),outer_full_rows=int(held.sum()),outer_strict_rows=int((held&metadata['strict']).sum()))
        records[ds]=dict(features=feature_bindings,folds=folds,evaluation_supervision=entry['evaluation_supervision'],metadata=entry['metadata'],rows=len(metadata['trace_id']));print('META_CAL_INPUTS_READY',ds,{k:(v['fit_rows'],v['policy_rows'],v['outer_strict_rows']) for k,v in folds.items()},flush=True);del raw
    write(M/'ALL4_CAL_META_INPUTS_AND_ISOLATED_SUPERVISION_READY.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=records,features239=True,feature_layout=dict(raw_frozen_local_node=179,frozen_H_graph_hidden=48,observable_parent_and_other_phase_auxiliary=list(AUX_NAMES)),total_new_feature_bytes=total,cache_cap_bytes=512*2**20,source_labels_not_in_feature_arrays=True,CAL_labels_explicitly_used_as_meta_supervision=True,outer_held_values_masked_per_model=True,new_neural_fits=0,new_CPU_model_fits=0,new_threshold_selections=0,TEST_EARLY_access=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print('ALL4_META_CAL_DATA_READY_NO_MODELS_FITTED',total,flush=True)
if __name__=='__main__':run()
