"""Bounded TRAIN-only production-parent replay inputs, no Torch or phase labels."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,resource,shutil,sys
import numpy as np
import h5py
P=Path(__file__).resolve().parent;R=P.parent;J=R/'next_observable_M06_portable_inference_20261202_v1';V=R/'next_all4_frozen_full_method_validation_readiness_20261201';A=R/'next_all4_dense_event_peer_lag_frontend_TRAIN_20261201'
LIBS=('hinet','ncedc','scedc','instance')
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    s=json.dumps(x,indent=2,allow_nan=False)
    with Path(p).open('x') as f:f.write(s)
def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8388608):h.update(b)
    return dict(path=p.resolve().relative_to(R.resolve()).as_posix(),bytes=p.stat().st_size,sha256=h.hexdigest())
def run():
    assert 'torch' not in sys.modules and shutil.disk_usage(P).free>=80*2**30
    resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30))
    plan=read(P/'KEEP_ADOPTION_METHOD_AND_ROLE_PRELOCK.json');assert plan['CAL_TEST_EARLY_label_access_for_fitting']==False
    out=P/'observable_inputs';out.mkdir(exist_ok=False)
    sp=importlib.util.spec_from_file_location('safe_raw_train',V/'prepare_native_lineage_replay_CPU.py');U=importlib.util.module_from_spec(sp);sp.loader.exec_module(U)
    sp=importlib.util.spec_from_file_location('safe_seisbench_io',V/'native_lineage_replay_20261201_225921/native/seisbench_io.py');reader=importlib.util.module_from_spec(sp);sp.loader.exec_module(reader)
    sys.path.insert(0,str(J/'lib'));from native_decoding import decode
    sources=read(R/'next_all4_own53_missing_phase_correctness_TRAIN_20261201/ALL4_MISSING_PHASE_CORRECTNESS_FIXED_PLAN_LOCK.json')['sources']
    result={};sample_bytes=0
    for ds in LIBS:
        rows,projection=U.projection(ds);enc=read(A/'encoded'/ds/'ENCODER_DONE.json')
        with np.load(enc['state']['path'],allow_pickle=False) as f:old={k:f[k] for k in ('row_index','unit','parent','duration','times','base_mass','candidate_valid','query_score')}
        take=old['query_score'].astype(int);assert len(take)==dict(hinet=408,ncedc=939,scedc=2180,instance=436)[ds]
        rid=old['row_index'][take].astype(int);config=read(J/'production_factory_20261202_000052/configs'/f'{ds}.json');prior=np.array(config['prior']);features=np.load(enc['features']['path'],mmap_mode='r',allow_pickle=False)
        selected={k:old[k][take] for k in ('row_index','unit','parent','duration','times','base_mass','candidate_valid')};selected['features']=features[take];selected['native_P_S']=np.stack([decode(selected['parent'],selected['times'],selected['base_mass'],prior,selected['duration'],m) for m in ('finite_only','NULL_aware')],1)
        reference=out/f'{ds}_ORIGINAL_OOF_ROUTING_FIELDS_NO_LABELS.npz'
        with reference.open('xb') as f:np.savez_compressed(f,**selected)
        observations=[rows[int(i)] for i in rid];meta=out/f'{ds}_TRAIN_OBSERVATIONS_NO_TRUTH.json';write(meta,dict(dataset=ds,inference=observations,original_row_index=rid.tolist(),role='train'))
        packet=out/f'{ds}_RAW_AND_CACHED_CURVES_NO_LABELS.h5'
        with h5py.File(U.D/'curves'/f'{ds}_train/curves.h5','r') as curves,h5py.File(packet,'x') as target:
            for i,raw_index in enumerate(rid):
                wave,valid=U.raw(observations[i],reader);g=curves[f'{raw_index:08d}'];assert g.attrs['trace_id']==observations[i]['trace_id'] and np.array_equal(valid,g['valid'][:]);prob=np.stack([g[k][:] for k in ('phaseP','phaseS','eqcctP')]);assert prob.shape==wave.shape
                sample_bytes+=wave.nbytes+valid.nbytes+prob.nbytes;assert sample_bytes<=4*2**30
                h=target.create_group(f'{i:08d}');h.attrs['trace_id']=str(observations[i]['trace_id']);h.create_dataset('wave',data=wave,compression='gzip',compression_opts=1);h.create_dataset('valid',data=valid,compression='gzip',compression_opts=1);h.create_dataset('curves',data=prob,compression='gzip',compression_opts=1)
                if (i+1)%250==0:print('TRAIN_OBSERVATION_EXPORT',ds,i+1,len(rid),flush=True)
        result[ds]=dict(rows=len(rid),observations=bind(meta),raw=bind(packet),old_fields=bind(reference),projection=projection,source_labels_binding=sources[ds]['FIT_phase'],source_canonical_binding=sources[ds]['canonical'],encoder_source=bind(Path(enc['state']['path'])))
        write(out/f'{ds}_INPUTS_READY_NO_LABELS.json',result[ds]);print('TRAIN_REPLAY_INPUTS_READY',ds,len(rid),packet.stat().st_size,flush=True)
    write(P/'ALL4_PRODUCTION_TRAIN_INPUTS_READY_NO_LABELS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),datasets=result,uncompressed_bytes=sample_bytes,new_fits=0,TRAIN_phase_values_read=False,current_source_values_read=False,CAL_TEST_EARLY_access=False))
    assert 'torch' not in sys.modules
if __name__=='__main__':run()
