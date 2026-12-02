"""Validate synthetic fixture content independently of authored paper metrics."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,h5py
from validate_episode import audit
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'synthetic/full_records'
def validate():
    checks=[]
    def ck(name,ok):
        checks.append(dict(check=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    index=json.loads((D/'INDEX.json').read_text());ck('synthetic index',index['data_origin']=='synthetic' and index['paper_metric_source'] is False)
    for e in sorted((D/'episodes').iterdir()):
        ck(e.name+' format',audit(e,True)['status']=='PASS')
        try:audit(e)
        except AssertionError:pass
        else:raise AssertionError('synthetic episode passed measured-only gate')
        cfg=json.loads((e/'config.json').read_text());out=json.loads((e/'outcome.json').read_text())
        with h5py.File(e/'streams.h5') as f:
            ck(e.name+' hdf5 provenance',f.attrs['data_origin']=='synthetic')
            t=f['physics/time_s'][:];state=f['physics/cube_state'][:];mass=cfg['mass_kg']
            velocity=np.gradient(state[:,:3],1/600,axis=0,edge_order=2)
            ck(e.name+' velocity consistency',np.max(np.abs(velocity-state[:,7:10]))<1e-8)
            force=f['physics/contact_force_N'][:].sum(1)+f['physics/gravity_force_N'][:]+f['physics/unmodeled_balancing_force_N'][:]
            ck(e.name+' disclosed balancing force identity',np.allclose(force,mass*f['physics/prescribed_acceleration_m_s2'][:],rtol=1e-7,atol=1e-18))
            gap=f['physics/gap_m'][:,1];expected=25e-9*(2e-9/(np.maximum(gap,0)+2e-9))**2
            ck(e.name+' attraction gap law',np.allclose(expected,f['physics/adhesion_force_N'][:,1,0],rtol=1e-9,atol=1e-20))
            err=np.linalg.norm(state[:,:3]-cfg['target_m'],axis=1);mx=float(err[t>=9].max())
            ck(e.name+' endpoint rescore',abs(mx-out['max_target_error_m'])<1e-12 and out['success_10um']==bool(mx<=1e-5))
            # Schematic cameras must be geometrically distinct and physically advancing frames differ.
            cam=f['observation/T_world_camera'][:]
            ck(e.name+' distinct cameras',not np.allclose(cam[:,0],cam[:,1]))
            ck(e.name+' RGB evolves',not np.array_equal(f['observation/rgb'][10],f['observation/rgb'][40]))
        controls=[json.loads(x) for x in (e/'controls.jsonl').read_text().splitlines()]
        for s in controls:
            p=np.array(s['allocator_probabilities']);l=np.array(s['allocator_logits']);expected=np.exp(l-l.max());expected/=expected.sum()
            ck(e.name+f' allocator {s["control_index"]}',np.allclose(p,expected) and s['allocator_choice']==int(l.argmax()))
            ck(e.name+f' timing {s["control_index"]}',abs(sum(s['component_wall_time_s'].values())-s['execution_wall_time_s'])<1e-10)
            with h5py.File(e/s['plan_file']) as f:
                ck(e.name+f' returns {s["control_index"]}',np.allclose(f['score'][:],f['reward_terms'][:].sum((2,3)),rtol=1e-5,atol=1e-6))
                expected=np.einsum('k,khd->hd',f['weights'][-1],f['actions'][-1])
                ck(e.name+f' MPPI {s["control_index"]}',np.allclose(expected,f['returned_sequence'][:],atol=1e-6))
    for d in sorted((D/'training').iterdir()):
        rows=[json.loads(x) for x in (d/'updates.jsonl').read_text().splitlines()];prev=None;mom=np.zeros(32)
        target=np.linspace(-.2,.2,32);ck(d.name+' 600 updates',len(rows)==600 and [r['update'] for r in rows]==list(range(1,601)))
        for row in rows:
            a=np.array(row['parameters_before']);b=np.array(row['parameters_after']);g=np.array(row['gradient'])
            ck(d.name+f' origin {row["update"]}',row['data_origin']=='synthetic' and row['paper_metric_source'] is False)
            if prev is not None:ck(d.name+f' continuity {row["update"]}',np.allclose(a,prev,atol=1e-12))
            mom=.9*mom+.1*g
            ck(d.name+f' gradient {row["update"]}',np.allclose(g,a-target,atol=1e-12))
            ck(d.name+f' optimizer {row["update"]}',np.allclose(b,a-row['learning_rate']*mom,atol=1e-12))
            ck(d.name+f' loss {row["update"]}',abs(row['loss_total']-.5*np.sum((a-target)**2))<1e-10)
            prev=b
        with h5py.File(d/'toy_parameter_history.h5') as f:ck(d.name+' final parameters',np.allclose(f['parameters'][-1],prev))
    with h5py.File(D/'precision/paired_outputs.h5') as f:
        ref=np.tanh(f['input'][:]@f['weights'][:]);q=np.tanh((f['int8_input'][:].astype('int32')@f['int8_weights'][:].astype('int32'))*f.attrs['input_scale']*f.attrs['weight_scale']).astype('float32')
        ck('precision FP32 recomputation',np.allclose(ref,f['fp32'][:]))
        ck('precision W8A8 recomputation',np.allclose(q,f['w8a8'][:],atol=1e-6))
        metrics=json.loads((D/'precision/metrics.json').read_text())
        for key in ['fp16','w8a8']:ck(key+' MAE',abs(float(np.abs(f[key][:]-ref).mean())-metrics[key+'_mae'])<1e-7)
    return dict(status='PASS',n_checks=len(checks),scope='synthetic fixture arithmetic and format only',failures=[],checks=checks)
if __name__=='__main__':
    try:result=validate()
    except Exception as e:result=dict(status='FAIL',error=str(e))
    (ROOT/'reports/validation_fixtures.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}));sys.exit(0 if result['status']=='PASS' else 1)
