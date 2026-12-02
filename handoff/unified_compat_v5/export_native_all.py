"""Map synthetic HDF5 fixtures into the recorded v225 visualization JSON layouts.
Always retains synthetic metadata and never overwrites real diagnostics.
"""
from pathlib import Path
import json,sys
import numpy as np,h5py
R=Path('/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106')
O=Path(sys.argv[2]);O.mkdir(exist_ok=True,parents=True)
episode=Path(sys.argv[1]);m=json.loads((episode/'manifest.json').read_text());assert m['data_origin']=='synthetic'
origin=dict(data_origin='synthetic',execution_source='synthetic_generator',paper_metric_source=False)
controls=[json.loads(x) for x in (episode/'controls.jsonl').read_text().splitlines()]
beliefs=[]
with h5py.File(episode/'streams.h5') as f:
    for i,c in enumerate(controls):
        p=f['belief/state'][i,:3];gt=f['physics/cube_state'][i*60,:3];g=float((p[2]-25e-6)*1e6)
        score=float(f['belief/events'][i,2,0]);errors=[]
        for view in range(2):
            cam=f['observation/T_world_camera'][i,view];K=f['observation/intrinsics'][i,view]
            pts=(np.stack([p,gt])-cam[:3,3])@cam[:3,:3];uv=pts@K.T;uv=uv[:,:2]/uv[:,2:]
            errors.append(float(np.linalg.norm(uv[0]-uv[1])))
        err=float(np.mean(errors))
        beliefs.append(dict(**origin,i=i*60,t=float(c['simulation_time_s']),hidden=f['belief/gru'][i].tolist(),
            events=f['belief/events'][i].tolist(),contact=f['belief/events'][i,:,0].tolist(),position=p.tolist(),goal=[75e-6,0.,25e-6],
            valid=[True,True],velocity_valid=[True],support_factor=dict(valid=True,score=score,gap_um=g,rms_px=errors,
                free_error_px=err,supported_error_px=err,position_m=p.tolist(),rotation_vector=[0.,0.,0.]),
            support_diagnostic_kind='synthetic numeric proxy, not image fitting',index_semantics='index into synthetic 600 Hz physics stream'))
        if False:continue
        with h5py.File(episode/c['plan_file']) as plan:
            acts=plan['actions'][-1];pr=plan['predicted_state'][-1,:,1:];flags=plan['feasible'][-1]
            tool=f['robot/T_world_tool'][i,:3,3];scale=np.array(m['action_scaling']['per_control'])
            tips=tool+np.cumsum(acts[:,:,:3]*scale[:3],axis=1)
            orient=pr[:,:,3:7][:,:,[3,0,1,2]] # canonical xyzw -> native wxyz
            paths=dict(pos=pr[:,:,:3].tolist(),orient=orient.tolist(),tool=tips.tolist(),flags=np.repeat(flags[:,None],c['H'],axis=1).tolist(),reward=plan['reward_terms'][-1].sum(-1).tolist())
            w=plan['weights'][-1];mean={}
            for key in ['pos','tool','reward']:mean[key]=np.einsum('k,k...->...',w,np.array(paths[key]))[None].tolist()
            q=np.einsum('k,khq->hq',w,orient);q/=np.linalg.norm(q,axis=1,keepdims=True);mean['orient']=q[None].tolist();mean['flags']=[[True]*c['H']]
            out=dict(**origin,t=float(c['simulation_time_s']),H=c['H'],K=c['K'],source='SYNTHETIC analytic fixture; not frozen M0',status='imagined',
                best=int(plan['best_sample_index'][-1]),proposal=acts.tolist(),paths=paths,initial=p.tolist(),tool=tool.tolist(),mean=mean,scores=plan['score'][-1].tolist(),weights=w.tolist(),
                mean_semantics='weighted synthetic trajectories; not independently imagined returned sequence',orientation='wxyz')
            (O/f'm0-{i}.json').write_text(json.dumps(out),encoding='utf-8')
(O/'belief.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in beliefs),encoding='utf-8')

def shape_signature(x):
    if isinstance(x,dict):return {k:shape_signature(v) for k,v in x.items()}
    if isinstance(x,list):return ['array',shape_signature(x[0]) if x else None]
    return type(x).__name__
def subset(expected,actual,path=''):
    if isinstance(expected,dict):
        assert isinstance(actual,dict),path
        for k,v in expected.items():assert k in actual,(path,k);subset(v,actual[k],path+'/'+k)
    elif isinstance(expected,list):
        assert isinstance(actual,list) and len(actual)==2,path;subset(expected[1],actual[1],path+'[]')
    else:assert expected==actual,(path,expected,actual)
native=json.loads((R/'sources/v225/belief.jsonl').read_text().splitlines()[0])
for b in beliefs:
    subset(shape_signature(native),shape_signature(b));assert len(b['hidden'])==128 and np.array(b['events']).shape==(3,3)
native=json.loads((R/'sources/v225/m0-210.json').read_text())
for p in O.glob('m0-*.json'):
    x=json.loads(p.read_text());subset(shape_signature(native),shape_signature(x))
    assert np.array(x['proposal']).shape==(x['K'],x['H'],5)
    assert np.array(x['paths']['orient']).shape==(x['K'],x['H'],4)
    assert np.allclose(np.linalg.norm(x['paths']['orient'],axis=-1),1)
result=dict(status='PASS',covered=['v225 belief.jsonl fields and types','v225 m0 forecast JSON fields and types','H/K shapes','xyzw to wxyz conversion'],
    not_covered=['actual robot observation transport','actual QAWM optimizer/checkpoint','CUDA kernel exports','full simulator state restoration','training native log writer'],
    origin='synthetic',real_reference='sources/v225/belief.jsonl and m0-210.json',
    interpretation='payload format compatibility for the named visualization interfaces, not experimental equivalence')
(O/'compatibility.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
