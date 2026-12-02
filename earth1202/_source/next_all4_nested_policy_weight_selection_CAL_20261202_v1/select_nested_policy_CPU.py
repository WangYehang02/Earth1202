"""Choose weights from inner-policy roles, then stitch each untouched outer-held subset."""
from pathlib import Path
import datetime,sys,numpy as np
N=Path(__file__).resolve().parent;R=N.parent;P=R/'next_all4_production_parent_KEEP_adoption_TRAIN_20261202_v1'
sys.path.insert(0,str(P));from keep_io import read,write,load,bind
from nested_policy_method import ORDER,choose,majority
def run():
 assert 'torch' not in sys.modules and read(N/'CODE_AND_FROZEN_INPUT_REFERENCES_DUAL_VERIFIED_BEFORE_SELECTION.json')['both_hosts_verified']
 ready=read(N/'ALL4_MATCHED_POLICY_FIELDS_AND_ROLES_READY_NO_SELECTION.json');choices={};outputs={};total=0
 for ds,folds in ready['datasets'].items():
  meta=load(R/folds['0']['metadata']['path']);n=len(meta['trace_id']);covered=np.zeros(n,np.uint8);points={a:np.full((n,2),np.nan) for a in ('with_peers','zero_peer')};parents={};native={};choices[ds]={};outputs[ds]={}
  for fold,ref in folds.items():
   assert bind(R/ref['supervision']['path'])==ref['supervision'];sup=load(R/ref['supervision']['path'])
   assert np.isnan(sup['y'][sup['outer_held']]).all() and not sup['negative'][sup['outer_held']].any()
   packets={}
   for family in ORDER:
    packets[family]={}
    for arm,b in ref['families'][family].items():
     assert bind(R/b['fields']['path'])==b['fields'];packets[family][arm]=load(R/b['fields']['path'],('trace_id','row_index','parent_B','native','predicted_time','outer_held'))
   reference=packets['M239']['with_peers'];pred={name:packets[name]['with_peers']['predicted_time'] for name in ORDER}
   choice=choose(sup['y'],sup['negative'],pred,reference['parent_B'],reference['native'],sup['policy_cal']);choice.update(supervision=ref['supervision'],outer_held_phase_values_absent=True)
   choices[ds][fold]=choice;total+=1;name=choice['selected_family'];held=sup['outer_held'];covered[held]+=1
   for arm in points:
    packet=packets[name][arm];assert np.array_equal(packet['outer_held'],held)
    points[arm][held]=packet['predicted_time'][held];parents[arm]=packet['parent_B'];native[arm]=packet['native']
   print('NESTED_POLICY_WEIGHT_CHOICE',ds,fold,name,flush=True)
  assert (covered==1).all()
  for arm,pred in points.items():
   assert not(np.isfinite(parents[arm])&~np.isfinite(pred)).any()
   path=N/(ds+'_'+arm+'_NESTED_POLICY_OOF_FIELDS_NO_LABELS.npz')
   with path.open('xb') as f:np.savez_compressed(f,trace_id=meta['trace_id'],row_index=meta['row_index'],primary=pred,parent_B=parents[arm],native=native[arm],fold=meta['fold'])
   outputs[ds][arm]=bind(path)
 final={ds:majority([choices[ds][str(i)]['selected_family'] for i in range(3)]) for ds in choices}
 assert total==12
 write(N/'ALL4_NESTED_POLICY_CHOICES_AND_OOF_FIELDS_FROZEN_BEFORE_CENTRAL_READOUT.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),choices=choices,methods=outputs,final_family_by_majority_of_inner_choices=final,new_model_fits=0,new_neural_fits=0,new_CPU_fits=0,new_source_fits=0,new_categorical_weight_choices=12,new_numeric_gamma_parameters=0,final_choice_uses_outer_performance=False,one_family_for_complete_P_S=True,matched_zero_peer_family=True,TEST_EARLY_access=False,historically_reused_CAL_development=True))
 print('ALL4_NESTED_POLICY_OOF_FIELDS_FROZEN_NO_CENTRAL_READOUT',final,flush=True)
if __name__=='__main__':run()
