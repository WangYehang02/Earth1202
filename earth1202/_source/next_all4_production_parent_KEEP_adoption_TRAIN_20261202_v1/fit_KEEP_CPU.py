"""A fixed paired correctness experiment; own outer closure units never fit/calibrate it."""
from pathlib import Path
import datetime,hashlib,json,resource,sys
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from keep_method import features,training_arrays,probabilities,decode,calibrate,closure_hash,ARMS,summary
P=Path(__file__).resolve().parent;R=P.parent;J=R/'next_observable_M06_portable_inference_20261202_v1';sys.path.insert(0,str(J/'lib'));from frozen_forest import FrozenForest
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    s=json.dumps(x,indent=2,allow_nan=False)
    with Path(p).open('x') as f:f.write(s)
def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8388608):h.update(b)
    return dict(path=p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=h.hexdigest())
def load(p,keys=None):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (f.files if keys is None else keys)}
def labels(ds,entry,a):
    src=entry['source_labels_binding'];p=Path(src['path']);assert bind(p)['sha256']==src['sha256'] and '_TRAIN_' in str(p)
    c=load(entry['source_canonical_binding']['path'],('row_index','exclude'));ci={int(v):i for i,v in enumerate(c['row_index'])};assert not c['exclude'][[ci[int(v)] for v in a['row_index']]].any()
    z=load(p,('row_index','y','negative'));lu={int(v):i for i,v in enumerate(z['row_index'])};ii=np.array([lu[int(v)] for v in a['row_index']]);y=z['y'][ii].astype(float);negative=z['negative'][ii].astype(bool)
    y=np.where(np.isfinite(y)&(y>=0)&(y<a['duration'][:,None]),y,np.nan)
    return y,negative
def export(model,path,x):
    out=dict(baseline=np.asarray(model._baseline_prediction,dtype=np.float64).reshape(-1),n_trees=np.array(len(model._predictors),np.int64))
    for i,p in enumerate(model._predictors):
        assert len(p)==1 and not p[0].nodes['is_categorical'].any();out[f'tree_{i:03d}']=p[0].nodes
    with path.open('xb') as f:np.savez_compressed(f,**out)
    error=float(abs(FrozenForest(path).probability(x[:128])-model.predict_proba(x[:128])[:,1]).max());assert error<=1e-12
    return error
def run():
    assert 'torch' not in sys.modules
    resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30));plan=read(P/'KEEP_ADOPTION_METHOD_AND_ROLE_PRELOCK.json');ready=read(P/'ALL4_PRODUCTION_TRAIN_INPUTS_READY_NO_LABELS.json');forward=read(P/'PRODUCTION_TRAIN_FORWARD_v1/ALL4_PRODUCTION_TRAIN_FIELDS_FROZEN_NO_LABELS.json')
    assert (P/'PRODUCTION_TRAIN_FIELDS_DUAL_VERIFIED_BEFORE_LABELS.json').exists();models=P/'models';models.mkdir(exist_ok=False);fields=P/'fields';fields.mkdir(exist_ok=False);outputs={};completed=0;policy_count=0
    for ds,record in forward['datasets'].items():
        assert bind(R/record['fields']['path'])==record['fields'];a=load(R/record['fields']['path']);entry=ready['datasets'][ds];old=load(R/entry['old_fields']['path'],('row_index','parent','native_P_S'));assert np.array_equal(old['row_index'],a['row_index']);y,negative=labels(ds,entry,a);d=features(a)
        units=a['unit'];outer=np.array([closure_hash(ds,u,'outer')%3 for u in units]);policy=np.array([closure_hash(ds,u,'policy')%10<3 for u in units]);assert set(outer)=={0,1,2}
        audit={name:summary(y,negative,p) for name,p in dict(original_OOF_parent=old['parent'],production_parent=a['parent'],original_OOF_native=old['native_P_S'][:,1],production_native=d['baseline']).items()}
        write(fields/f'{ds}_ROUTING_DIAGNOSTIC_TRAIN_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),metrics=audit,in_sample_B1_overlap_possible=True,not_unbiased_generalization_score=True,source_phase_binding=entry['source_labels_binding'],CAL_TEST_EARLY_access=False))
        print('PRODUCTION_ROUTING_TRAIN_DIAGNOSTIC',ds,{k:{ph:round(v[ph]['F1']*100,3) for ph in ('P','S')} for k,v in audit.items()},flush=True)
        oof={arm:np.full((len(units),2),np.nan) for arm in ARMS};final={};fits=[]
        for version in ('outer0','outer1','outer2','final'):
            held=np.zeros(len(units),bool) if version=='final' else outer==int(version[-1]);fit=~held&~policy;cal=~held&policy
            assert fit.any() and cal.any() and not (fit&cal).any() and not (held&(fit|cal)).any()
            assert not (set(units[held].tolist())&set(units[fit|cal].tolist()))
            for arm in ARMS:
                folder=models/ds/arm/version;folder.mkdir(parents=True,exist_ok=False);x,target,weight=training_arrays(d,arm,y,negative,np.flatnonzero(fit));assert set(target)=={0,1}
                with threadpool_limits(limits=2):
                    model=HistGradientBoostingClassifier(**plan['learning']);model.fit(x,target,sample_weight=weight)
                    path=folder/'MODEL.joblib'
                    with path.open('xb') as f:joblib.dump(model,f,compress=3)
                    completed+=1;forest=folder/'FROZEN_FOREST.npz';error=export(model,forest,x);prob=probabilities(model,d,arm);cfg=calibrate(d,prob,y,negative,np.flatnonzero(cal),plan['gamma_grid']);policy_count+=1
                prediction=decode(d,prob,cfg,np.flatnonzero(held)) if held.any() else decode(d,prob,cfg)
                if held.any():oof[arm][held]=prediction
                else:final[arm]=dict(model=bind(path),forest=bind(forest),policy=cfg)
                masks=folder/'UNIT_ROLE_MASKS_NO_PHASE_VALUES.npz'
                with masks.open('xb') as f:np.savez_compressed(f,row_index=a['row_index'],unit=units,fit=fit,policy_cal=cal,outer_held=held)
                item=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=ds,arm=arm,version=version,model=bind(path),forest=bind(forest),policy=cfg,masks=bind(masks),fit_rows=int(fit.sum()),policy_rows=int(cal.sum()),outer_rows=int(held.sum()),model_features=x.shape[1],fit_candidate_rows=len(target),forest_export_error=error,code_sha256=bind(__file__)['sha256'],feature_decoder_sha256=bind(P/'keep_method.py')['sha256'],TRAIN_labels_only=True,CAL_TEST_EARLY_access=False,new_CPU_model_fits=1,new_neural_fits=0,new_threshold_pair_selections=1)
                write(folder/'MODEL_AND_POLICY_FIT_DONE.json',item);fits.append(bind(folder/'MODEL_AND_POLICY_FIT_DONE.json'));print('KEEP_CORRECTNESS_FIT_DONE',ds,arm,version,'FIT',int(fit.sum()),'CAL',int(cal.sum()),'GAMMA',cfg['gamma'],'TOTAL',completed,flush=True)
        out=fields/f'{ds}_OUTER_OOF_PREDICTIONS_NO_LABELS.npz'
        with out.open('xb') as f:np.savez_compressed(f,row_index=a['row_index'],unit=units,outer_fold=outer,baseline=d['baseline'],**oof)
        outputs[ds]=dict(prediction=bind(out),final=final,fit_locks=fits,rows=len(units),supervision=entry['source_labels_binding'])
    assert completed==plan['planned_CPU_model_fits']==32 and policy_count==32
    write(P/'ALL4_KEEP_MODELS_AND_TRAIN_OOF_PREDICTIONS_FROZEN.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=outputs,primary=ARMS[0],control=ARMS[1],new_CPU_model_fits=completed,new_neural_fits=0,new_threshold_pair_selections=policy_count,new_threshold_parameter_selections=2*policy_count,role_isolation='Closure unit disjoint fit/policy/own outer-held. Frozen upstream B1 not fully nested; diagnosis only until complete frozen development-CAL readout.',CAL_TEST_EARLY_access_for_fit=False,adopted=False));print('ALL4_KEEP_CORRECTNESS_FIT_COMPLETE',completed,flush=True)
if __name__=='__main__':run()
