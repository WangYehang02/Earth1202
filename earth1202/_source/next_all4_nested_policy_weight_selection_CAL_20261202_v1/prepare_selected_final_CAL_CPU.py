"""Freeze majority-selected TRAIN weights, already-used final CAL role packets and the exact4 new final fits."""
from pathlib import Path
import datetime,sys,numpy as np
N=Path(__file__).resolve().parent;R=N.parent;M=R/'next_all4_grouped_CAL_candidate_stack_20261202_v1';G=R/'next_all4_matched_frontend_broader_TRAIN_population_20261202_v1';W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1'
sys.path[:0]=[str(M),str(P)];from keep_io import read,write,load,bind
from meta_stack_method import target_arrays
def run():
 assert 'torch' not in sys.modules
 gate=read(N/'ALL4_NESTED_POLICY_CAL_OOF_DEVELOPMENT_RESULTS_AND_FINAL_GATE.json');assert gate['predeclared_gate_passed']
 choices=read(N/'ALL4_NESTED_POLICY_CHOICES_AND_OOF_FIELDS_FROZEN_BEFORE_CENTRAL_READOUT.json');plan=read(N/'NESTED_POLICY_WEIGHT_SELECTION_BEFORE_SELECTOR_IMPLEMENTATION_AND_READOUT.json');assert gate['final_family_by_inner_majority']==choices['final_family_by_majority_of_inner_choices']
 roles=read(M/'ALL4_FINAL_CAL_ROLE_PACKETS_READY_BEFORE_FINAL_FITS.json');oldfinal=read(M/'ALL8_SINGLE_FINAL_CAL_HEADS_AND_POLICIES_FROZEN.json');raws=read(G/'ALL8_MATCHED_POPULATION_RAW_CNN_FROZEN_NO_CAL_READOUT.json');graphs=read(G/'ALL16_MATCHED_POPULATION_GRAPH_MODELS_AND_CAL_FIELDS_FROZEN_NO_READOUT.json');w=read(W/'ALL8_RAW_NEURAL_WEIGHTS_POLICIES_AND_FIELDS_FROZEN_NO_HELD_LABELS.json');h=read(H/'ALL8_GRAPH_MODELS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json');out={};jobs=[]
 for ds,family in choices['final_family_by_majority_of_inner_choices'].items():
  entry=read(R/plan['candidate_families'][family]/'ALL4_CAL_META_INPUTS_AND_ISOLATED_SUPERVISION_READY.json')['datasets'][ds];supref=roles['datasets'][ds]['supervision'];assert bind(R/supref['path'])==supref;sup=load(R/supref['path'])
  assert not sup['outer_held'].any() and not(sup['fit']&sup['policy_cal']).any() and (sup['fit']|sup['policy_cal']).sum()==sup['strict'].sum()
  arms={}
  for arm,feature in entry['features'].items():
   for key in ('features','observable_base'):assert bind(R/feature[key]['path'])==feature[key]
   a=load(R/feature['observable_base']['path']);x=np.load(R/feature['features']['path'],mmap_mode='r',allow_pickle=False);assert x.shape==(len(a['trace_id']),2,19,239) and x.dtype==np.float16 and np.array_equal(sup['trace_id'],a['trace_id'])
   xx,y,weight,audit=target_arrays(x,a,sup['y'],sup['negative'],sup['fit']);assert np.isfinite(xx).all()
   if family=='M239':
    neural=dict(raw_checkpoint=w['datasets'][ds]['raw_wave_and_prob']['checkpoint'],graph_checkpoint=h['datasets'][ds][arm]['checkpoint'],profile='existing_H_and_TRAIN_B_child_quality')
    reused=oldfinal['datasets'][ds][arm]
    for k in ('model','forest','fields'):assert bind(R/reused[k]['path'])==reused[k]
   else:
    pop='matched_small' if family=='G_small239' else 'broader';gr=graphs['datasets'][pop][ds][arm] if family!='Q239' else read(R/'next_all4_observed_overlap_peer_parity_TRAIN_CAL_20261202_v1/ALL4_COMMON_PEER_GRAPH_WEIGHTS_AND_CAL_FIELDS_FROZEN_NO_LABELS.json')['datasets'][ds][arm]
    neural=dict(raw_checkpoint=raws['datasets'][ds][pop]['checkpoint'],graph_checkpoint=gr['checkpoint'],profile='new_H_quality_no_child_in_meta_features')
    reused=None;jobs.append(dict(dataset=ds,arm=arm,family=family))
   for b in (neural['raw_checkpoint'],neural['graph_checkpoint']):assert bind(R/b['path'])==b
   arms[arm]=dict(feature=feature,neural=neural,reused_final_record=reused,target_audit=audit)
   del xx,y,weight,x
  out[ds]=dict(family=family,supervision=supref,arms=arms,fit_rows=int(sup['fit'].sum()),policy_rows=int(sup['policy_cal'].sum()))
 assert len(jobs)==gate['new_final_CPU_models_released']==4
 write(N/'ALL4_SELECTED_FINAL_WEIGHT_CONFIGS_AND_CAL_ROLES_PRELOCK.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=out,new_CPU_jobs=jobs,new_CPU_models_planned=len(jobs),M_final_heads_exact_reuse=8-len(jobs),new_NN_fits=0,new_source_fits=0,final_CAL_roles_exact_preexisting_M=True,final_weight_choices_frozen_before_final_fits=True,shared_HGB_parameters_unchanged=True,unknown_not_noise=True,TEST_EARLY_access=False))
 print('NESTED_FINAL4_CPU_INPUTS_READY_AND4_M_FINAL_HEADS_REUSED',flush=True)
if __name__=='__main__':run()
