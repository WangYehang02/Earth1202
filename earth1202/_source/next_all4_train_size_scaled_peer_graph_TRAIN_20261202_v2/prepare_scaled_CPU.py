"""Bind H parents and materialize the four unchanged small-library methods."""
from pathlib import Path
import sys,datetime,numpy as np
B=Path(__file__).resolve().parent;R=B.parent;H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1';sys.path.insert(0,str(P));from keep_io import read,write,load,bind
def run():
    assert 'torch' not in sys.modules
    budgets=read(B/'TRAIN_SIZE_AND_FROZEN_STEP_BUDGETS.json');source=read(H/'ALL8_GRAPH_MODELS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json');records={};new=[]
    for ds,arms in source['datasets'].items():
        records[ds]={}
        for arm,record in arms.items():
            assert bind(R/record['prediction']['path'])==record['prediction'];a=load(R/record['prediction']['path']);time=a['coarse_times'];parent=a['primary_keep_finite'];distance=np.where(np.isfinite(time)&np.isfinite(parent[:,:,None]),abs(time-parent[:,:,None]),np.inf);assert np.all((distance.min(-1)<=1e-4)|~np.isfinite(parent))
            records[ds][arm]=dict(parent=record,rows=len(a['row_index']),parent_points_are_coarse_candidates=True)
            if budgets['datasets'][ds]['max_steps']>2000:new.append(dict(dataset=ds,arm=arm,max_steps=budgets['datasets'][ds]['max_steps']));continue
            folder=B/'reused'/ds/arm;folder.mkdir(parents=True,exist_ok=False);p=folder/'POLICY_AND_QUERY_SCALED_FIELDS_NO_LABELS.npz'
            with p.open('xb') as f:np.savez_compressed(f,**{k:a[k] for k in ('row_index','unit','policy_cal','query_held','coarse_times','candidate_valid','duration')},baseline=parent,native_baseline=a['baseline'],primary_keep_finite=parent)
            write(folder/'IDENTITY_METHOD_FROZEN_NO_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=ds,arm=arm,parent=record,checkpoint=record['checkpoint'],prediction=bind(p),policy=dict(identity=True,selected_step=2000,parent_F1=None,gamma=[None,None]),initial_model_hash=record['initial_model_hash'],training_sample_hash=record['training_sample_hash'],new_neural_fits=0,new_CPU_fits=0,new_threshold_triplet_selections=0,new_threshold_parameters=0,exact_H_reuse=True,query_held_labels_read=False,CAL_TEST_EARLY_access=False))
    assert len(new)==4 and {v['dataset'] for v in new}=={'ncedc','scedc'}
    write(B/'ALL4_SCALED_PARENT_INPUTS_READY_NO_PHASES.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=records,new_jobs=new,reused_method_count=4,parent_architecture=H.name,legacy_budget_key_clarification='reuse_existing_T_two_arms is an inherited v1 budget field name only; every actual reused checkpoint and parent is H, never T.',source_inputs=bind(H/'ALL4_GRAPH_TRAIN_INPUTS_READY_NO_PHASES.json'),phase_values_read=False,current_source_values_read=False,new_fits=0,CAL_TEST_EARLY_access=False))
    print('SCALED_INPUTS_READY_FOUR_REUSED_FOUR_NEW',new,flush=True)
if __name__=='__main__':run()
