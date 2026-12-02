"""Prepare TRAIN-only fitting/policy labels; never place query-held labels on the GPU."""
from pathlib import Path
import datetime,hashlib,json,sys
import numpy as np
W=Path(__file__).resolve().parent;R=W.parent
def read(p):return json.loads(Path(p).read_text())
def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8388608):h.update(b)
    return dict(path=p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=h.hexdigest())
def run():
    assert 'torch' not in sys.modules;ready=read(W/'ALL4_RAW_RESIDUAL_PATCH_INPUTS_READY_NO_LABELS.json');source=read(R/'next_all4_own53_missing_phase_correctness_TRAIN_20261201/ALL4_MISSING_PHASE_CORRECTNESS_FIXED_PLAN_LOCK.json')['sources'];out={}
    for ds,entry in ready['datasets'].items():
        with np.load(R/entry['index']['path'],allow_pickle=False) as f:a={k:f[k] for k in f.files}
        with np.load(source[ds]['canonical']['path'],allow_pickle=False) as f:lu={int(v):i for i,v in enumerate(f['row_index'])};blocked=f['exclude'][[lu[int(v)] for v in a['row_index']]]
        original=a['fit_mask']&~blocked;policy=np.array([int(hashlib.sha256(f'20261202|raw4sec|{ds}|{u}'.encode()).hexdigest()[:16],16)%10<3 for u in a['unit']]);fit=original&~policy;cal=original&policy
        assert not (set(a['unit'][a['held_mask']].tolist())&set(a['unit'][original].tolist()))
        with np.load(entry['TRAIN_fit_supervision_binding']['path'],allow_pickle=False) as f:
            lookup={int(v):i for i,v in enumerate(f['row_index'])};ii=[lookup[int(v)] for v in a['row_index']];y=f['y'][ii].astype(float);negative=f['negative'][ii].astype(bool)
        y[~original]=np.nan;negative[~original]=False;assert not np.isfinite(y[a['held_mask']]).any() and not negative[a['held_mask']].any()
        y=np.where(np.isfinite(y)&(y>=0)&(y<a['duration'][:,None]),y,np.nan)
        context=np.load(entry['frozen_context_features']['path'],mmap_mode='r',allow_pickle=False);valid=a['candidate_valid']&np.isfinite(a['times']);x=context[fit][valid[fit]].astype(np.float64);mean=x.mean(0);scale=np.maximum(x.std(0),1e-4);del x
        path=W/'data'/ds/'FIT_AND_POLICY_ONLY_SUPERVISION_NO_HELD_PHASES.npz'
        with path.open('xb') as f:np.savez_compressed(f,row_index=a['row_index'],unit=a['unit'],y=y,negative=negative,fit=fit,policy_cal=cal,query_held=a['held_mask'],context_mean=mean,context_scale=scale)
        out[ds]=dict(supervision=bind(path),fit_rows=int(fit.sum()),policy_rows=int(cal.sum()),query_held_rows=int(a['held_mask'].sum()),canonical_excluded_rows=int(blocked.sum()),query_held_labels_present=False);print('RAW_POSTERIOR_FIT_ONLY_LABELS_READY',ds,out[ds]['fit_rows'],out[ds]['policy_rows'],out[ds]['query_held_rows'],flush=True)
    path=W/'ALL4_RAW_POSTERIOR_FIT_ONLY_SUPERVISION_READY.json'
    with path.open('x') as f:json.dump(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=out,new_neural_fits=0,TRAIN_fit_labels_only=True,query_held_labels_present=False,CAL_TEST_EARLY_access=False),f,indent=2)
if __name__=='__main__':run()
