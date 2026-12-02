"""Seal all24 actual heads and cross-fitted held predictions without reading evaluation truth."""
from pathlib import Path
import datetime,sys,numpy as np
M=Path(__file__).resolve().parent;R=M.parent;P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path.insert(0,str(P))
from keep_io import read,write,load,bind
def run():
    status=read(M/'META_CPU_CONTROLLER_STATUS.json');assert not status['active'] and not status['failed'] and len(status['completed'])==24
    ready=read(M/'ALL4_CAL_META_INPUTS_AND_ISOLATED_SUPERVISION_READY.json');records={};methods={};matched={};total=0
    for ds,entry in ready['datasets'].items():
        records[ds]={};methods[ds]={};matched[ds]={}
        metadata=load(R/entry['metadata']['path'])
        for arm,feature in entry['features'].items():
            a=load(R/feature['observable_base']['path']);stitched=np.full(a['parent_B'].shape,np.nan);covered=np.zeros(len(stitched),np.uint8);records[ds][arm]={}
            for fold in ('0','1','2'):
                folder=M/'outer_models'/ds/arm/f'fold{fold}';fit=read(folder/'MODEL_FIT_COMPLETE.json');cfg=read(folder/'MODEL_AND_POLICY_FROZEN.json')
                assert fit['new_CPU_model_fits']==cfg['new_CPU_model_fits']==1;assert cfg['fold']==fold and cfg['dataset']==ds and cfg['arm']==arm
                for key in ('model','forest','fields','outer_prediction'):assert bind(R/cfg[key]['path'])==cfg[key]
                pred=load(R/cfg['outer_prediction']['path']);held=metadata['fold']==int(fold)
                assert np.array_equal(pred['trace_id'],a['trace_id'][held]) and np.array_equal(pred['row_index'],a['row_index'][held])
                assert np.array_equal(pred['parent_B'],a['parent_B'][held],equal_nan=True) and np.array_equal(pred['native'],a['native'][held],equal_nan=True)
                assert not(np.isfinite(pred['parent_B'])&~np.isfinite(pred['primary'])).any()
                stitched[held]=pred['primary'];covered[held]+=1;records[ds][arm][fold]=dict(fit=bind(folder/'MODEL_FIT_COMPLETE.json'),frozen=bind(folder/'MODEL_AND_POLICY_FROZEN.json'),record=cfg);total+=1
            assert (covered==1).all()
            p=M/f'{ds}_{arm}_CROSS_FITTED_CAL_FIELDS_NO_LABELS.npz'
            with p.open('xb') as f:np.savez_compressed(f,trace_id=a['trace_id'],row_index=a['row_index'],primary=stitched,parent_B=a['parent_B'],native=a['native'],fold=metadata['fold'])
            methods[ds][arm]=bind(p)
        for fold in ('0','1','2'):
            left,right=[records[ds][arm][fold]['record'] for arm in ('with_peers','zero_peer')]
            assert left['target_audit']['target_weight_sampling_sha256']==right['target_audit']['target_weight_sampling_sha256']
            assert left['fit_rows']==right['fit_rows'] and left['policy_rows']==right['policy_rows'] and left['outer_held_rows']==right['outer_held_rows']
            matched[ds][fold]=dict(target_weight_sampling_exact=True,roles_exact=True,features_dimensions_both=239)
    assert total==24
    write(M/'ALL4_CAL_META_MODELS_AND_OOF_FIELDS_FROZEN_BEFORE_CENTRAL_READOUT.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=records,methods=methods,matched_capacity=matched,new_CPU_model_fits=24,new_NN_fits=0,new_source_fits=0,new_gamma_pair_selections=24,new_numeric_parameters=48,outer_held_targets_masked_per_model=True,CAL_explicitly_used_for_fit_and_policy=True,central_outer_OOF_labels_not_yet_read=True,OOF_is_not_single_final_deployment=True,final_heads_fitted=0,TEST_EARLY_access=False))
    print('ALL24_CAL_META_HEADS_POLICIES_AND_OOF_FIELDS_FROZEN_NO_HELD_READOUT',flush=True)
if __name__=='__main__':run()
