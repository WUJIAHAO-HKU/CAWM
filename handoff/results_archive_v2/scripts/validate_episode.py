"""Validate future model-closed-loop records against the declared contract.
Requires numpy, h5py, jsonschema. This checks structure, not physical truth.
"""
from pathlib import Path
import argparse,json,hashlib,sys

def audit(path,allow_synthetic=False):
    import numpy as np
    import h5py,jsonschema
    root=Path(__file__).resolve().parents[1]
    spec=json.loads((root/'specifications/recording_contract.json').read_text())
    schema=json.loads((root/'specifications/episode_manifest.schema.json').read_text())
    m=json.loads((path/'manifest.json').read_text())
    jsonschema.validate(m,schema)
    assert m.get('template_only') is not True,'template is not an episode'
    if m['data_origin']=='synthetic':
        assert allow_synthetic,'Synthetic record rejected: use --allow-synthetic for format tests only'
        assert m['execution_source']=='synthetic_generator' and m['paper_metric_source'] is False
    else:
        assert m['execution_source']=='model_closed_loop','this validator scores learned closed-loop records only'
    assert len(m['joint_names'])==m['dimensions']['J']
    files={r['path']:r for r in m['files']}
    required={'streams.h5','controls.jsonl','outcome.json'}
    assert required<=files.keys(),'manifest lacks required files'
    for rel,r in files.items():
        p=(path/rel).resolve();assert p.is_relative_to(path.resolve()),'path escape'
        assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],'file checksum mismatch: '+rel
    def shape(layout,dims):
        return tuple(x if isinstance(x,int) else dims[x[:-2]]+1 if x.endswith('+1') else dims[x] for x in layout)
    with h5py.File(path/'streams.h5') as f:
        for key,d in spec['streams'].items():
            assert key in f,'missing '+key
            assert f[key].shape==shape(d['shape'],m['dimensions']),'shape '+key
            assert f[key].dtype==np.dtype(d['dtype']),'dtype '+key
        for key in ['observation/time_s','physics/time_s']:
            a=f[key][:];assert np.isfinite(a).all() and np.all(np.diff(a)>0),'clock '+key
        for key in ['belief/events']:
            a=f[key][:];assert np.all(np.isfinite(a)) and np.all((a>=0)&(a<=1)),'event scores'
        for key in ['action/requested','action/commanded']:
            a=f[key][:];assert np.isfinite(a).all() and np.max(np.abs(a))<=1.00001,'normalized actions'
        valid=f['belief/valid'][:]
        for key in ['belief/state','belief/gru','belief/nodes','belief/edges']:
            assert np.isfinite(f[key][:][valid]).all(),'invalid finite estimate '+key
        for key in ['physics/cube_state','physics/gap_m','physics/contact_force_N','physics/adhesion_force_N','physics/friction_force_N','physics/torque_Nm']:
            assert np.isfinite(f[key][:]).all(),'nonfinite truth '+key
        for key in ['belief/state','physics/cube_state']:
            q=f[key][:,3:7];q=q[valid] if key.startswith('belief') else q
            assert np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-3),'quaternion norm '+key
        times=f['observation/time_s'][:]
    steps=[json.loads(x) for x in (path/'controls.jsonl').read_text().splitlines() if x.strip()]
    assert len(steps)==m['dimensions']['T']
    for i,s in enumerate(steps):
        assert s['control_index']==i and s['observation_index']==i and abs(s['simulation_time_s']-times[i])<1e-6,'control synchronization'
        assert all(type(s[k]) is int and s[k]>0 for k in ['H','K','I'])
        assert s['plan_origin'] in ['current','cached']
        assert s['actual_backend_precision'] in ['FP32','FP16','W8A8'],'backend missing'
        assert s['execution_wall_time_s']>=0 and s['peak_gpu_memory_bytes']>=0
        assert s['plan_file'] in files,'unhashed planning file'
        dims={k:s[k] for k in ['H','K','I']};dims['R']=len(m['reward_term_names'])
        with h5py.File(path/s['plan_file']) as f:
            for key,d in spec['planning_streams'].items():
                assert key in f and f[key].shape==shape(d['shape'],dims),'planning shape '+key
                assert f[key].dtype==np.dtype(d['dtype']),'planning dtype '+key
            mask=f['feasible'][:];w=f['weights'][:];scores=f['score'][:]
            assert np.isfinite(w).all() and (w>=0).all() and np.all(w[~mask]==0)
            assert np.isfinite(scores[mask]).all()
            assert np.isfinite(f['predicted_state'][:][mask]).all()
            assert np.isfinite(f['actions'][:]).all() and np.isfinite(f['returned_sequence'][:]).all()
            for j in range(s['I']):
                k=int(f['best_sample_index'][j])
                if mask[j].any():
                    assert abs(w[j].sum()-1)<1e-5 and 0<=k<s['K'] and mask[j,k]
                    assert scores[j,k]>=scores[j,mask[j]].max()-1e-6
                else:assert k==-1 and w[j].sum()==0
    outcome=json.loads((path/'outcome.json').read_text())
    assert outcome['data_origin']==m['data_origin']
    assert type(outcome['success_10um']) is bool and type(outcome['success_5um']) is bool
    assert outcome['completed_control_steps']<=m['criteria']['timeout_controls']
    if outcome['success_10um']:
        assert outcome['stable_window_end_s']-outcome['stable_window_start_s']>=m['criteria']['stable_observation_s']-1e-6
        assert outcome['max_target_error_m']<=m['criteria']['target_tolerance_m']
    if outcome['success_5um']:assert outcome['success_10um'] and outcome['max_target_error_m']<=5e-6
    return dict(status='PASS',scope='recording structure and internal consistency only; re-score physics with original evaluator')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args()
    try:r=audit(a.episode,a.allow_synthetic)
    except Exception as e:r=dict(status='FAIL',error=str(e))
    print(json.dumps(r));sys.exit(0 if r['status']=='PASS' else 1)
