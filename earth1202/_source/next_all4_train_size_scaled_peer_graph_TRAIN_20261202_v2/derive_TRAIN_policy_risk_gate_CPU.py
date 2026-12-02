from pathlib import Path
import datetime,sys,numpy as np
B=Path(__file__).resolve().parent;R=B.parent;H=R/'next_all4_local_posterior_peer_graph_TRAIN_20261202_v1';W=R/'next_all4_raw_waveform_local_residual_TRAIN_20261202_v1';sys.path.insert(0,str(H));from graph_inputs import read,write,load,bind
from graph_method import counts,f1
from risk_gate import gate
def run():
    assert 'torch' not in sys.modules
    registration=read(B/'RISK_SECONDARY_PROTOCOL_BEFORE_POLICY_BOOTSTRAP.json');assert bind(Path(__file__))==registration['code']
    source=read(B/'ALL8_SCALED_METHODS_AND_TRAIN_POLICIES_FROZEN_NO_HELD_LABELS.json');records={};decisions=0
    for di,(ds,arms) in enumerate(source['datasets'].items()):
        sup=load(W/'data'/ds/'FIT_AND_POLICY_ONLY_SUPERVISION_NO_HELD_PHASES.npz',('row_index','y','negative','query_held'));assert np.isnan(sup['y'][sup['query_held']]).all();lu={int(v):i for i,v in enumerate(sup['row_index'])};records[ds]={}
        for ai,(arm,record) in enumerate(arms.items()):
            a=load(R/record['prediction']['path']);ii=np.array([lu[int(v)] for v in a['row_index']]);policy=a['policy_cal'];y=sup['y'][ii][policy];negative=sup['negative'][ii][policy];old=a['baseline'][policy];primary=a['primary_keep_finite'][policy];units=np.unique(a['unit'][policy]);cells=np.zeros((len(units),2,2,3),int)
            for ui,u in enumerate(units):
                m=a['unit'][policy]==u;cells[ui,0]=counts(y[m],negative[m],old[m]);cells[ui,1]=counts(y[m],negative[m],primary[m])
            draw=np.random.default_rng(20311202+100*di+ai).integers(len(units),size=(1000,len(units)));c=cells[draw].sum(1);den=2*c[...,0]+c[...,1]+c[...,2];values=np.divide(2*c[...,0],den,out=np.full(den.shape,np.nan),where=den>0);delta=(values[:,1]-values[:,0])*100;allow=[];interval=[];changed=[]
            for ph in (0,1):
                same=(~np.isfinite(old[:,ph])&~np.isfinite(primary[:,ph]))|(np.isfinite(old[:,ph])&np.isfinite(primary[:,ph])&(abs(old[:,ph]-primary[:,ph])<=1e-5));active=bool((~same).any());finite=delta[:,ph][np.isfinite(delta[:,ph])];ci=np.quantile(finite,[.025,.975]).tolist() if len(finite) else [None,None];allow.append(bool(active and ci[0] is not None and ci[0]>0.));interval.append(ci);changed.append(active);decisions+=int(active)
            candidate=gate(old,primary,allow);base=counts(y,negative,old);new=counts(y,negative,candidate);tail=any((np.isfinite(y)&(abs(ref-y)<=.5000001)&(abs(candidate-y)>30)).any() for ref in (old,a['native_baseline'][policy]));failed=bool((new[:,0]<base[:,0]).any() or (np.isfinite(f1(base))&(f1(new)+1e-12<f1(base))).any() or tail)
            if failed:allow=[False,False]
            records[ds][arm]=dict(allow_phase=allow,primary_changed_on_policy=changed,policy_delta_pp_bootstrap95=interval,policy_units=len(units),post_gate_nonregression_failed=failed,source_prediction=record['prediction']);print('TRAIN_POLICY_UNIT_RISK_GATE',ds,arm,allow,interval,flush=True)
    write(B/'ALL8_RISK_SECONDARY_PHASE_GATES_FROZEN_FROM_TRAIN_POLICY.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=records,bootstrap_replicates=1000,fixed_nominal_CI=.95,data_derived_phase_gate_decisions=decisions,new_neural_fits=0,new_CPU_fits=0,new_gamma_or_checkpoint_selection=0,TRAIN_policy_phase_values_only=True,query_held_phase_values_absent_from_packet=True,CAL_TEST_EARLY_access=False,interpretation='Conditional TRAIN unit bootstrap, not a formal guarantee of future safety. Secondary designed after raw TRAIN query readout; that query split is reused development evidence.'))
if __name__=='__main__':run()
