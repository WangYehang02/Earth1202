"""Create one final CAL fit/policy split only after pre-registered outer-OOF success."""
from pathlib import Path
import datetime,hashlib,sys,numpy as np
M=Path(__file__).resolve().parent;R=M.parent;P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path.insert(0,str(P))
from keep_io import read,write,load,bind
def run():
    result=read(M/'ALL4_GROUPED_CAL_META_OOF_DEVELOPMENT_RESULTS.json')
    assert result['proceed_to_fit_single_final_allCAL_heads'] and result['new_severe_union']==0
    ready=read(M/'ALL4_CAL_META_INPUTS_AND_ISOLATED_SUPERVISION_READY.json');records={}
    for ds,entry in ready['datasets'].items():
        truth=load(R/entry['evaluation_supervision']['path']);metadata=load(R/entry['metadata']['path']);assert np.array_equal(truth['trace_id'],metadata['trace_id'])
        split=np.asarray([int(hashlib.sha256(f'CAL-meta-fit-policy/v1/{ds}/{u}'.encode()).hexdigest()[:16],16)%10<3 for u in metadata['component']])
        fit=metadata['strict']&~split;policy=metadata['strict']&split;held=np.zeros(len(fit),bool)
        assert fit.any() and policy.any() and not(set(metadata['component'][fit])&set(metadata['component'][policy]))
        p=M/'data'/ds/'FINAL_CAL_FIT_POLICY_NO_OUTER_HOLD.npz'
        with p.open('xb') as f:np.savez_compressed(f,trace_id=metadata['trace_id'],y=truth['y'],negative=truth['negative'],fit=fit,policy_cal=policy,outer_held=held,strict=metadata['strict'],component=metadata['component'],fold=metadata['fold'])
        records[ds]=dict(supervision=bind(p),fit_rows=int(fit.sum()),policy_rows=int(policy.sum()),random_state=20261202+100*('hinet','ncedc','scedc','instance').index(ds)+3)
    write(M/'ALL4_FINAL_CAL_ROLE_PACKETS_READY_BEFORE_FINAL_FITS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=records,outer_OOF_success_gate=bind(M/'ALL4_GROUPED_CAL_META_OOF_DEVELOPMENT_RESULTS.json'),planned_new_CPU_models=8,new_CPU_models=0,not_independent_calibration_evaluation=True,TEST_EARLY_access=False))
    print('ALL4_FINAL_CAL_FIT_POLICY_PACKETS_READY_ZERO_FINAL_FITS',flush=True)
if __name__=='__main__':run()
