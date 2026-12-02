"""Causal replay of the H10 checkpoint's28-control contact-vision failure."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json,sys,time,traceback
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;S=D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
job=S/'jobs/M0-H10-runtime-v2-U10';plan=json.loads((job/'plan.json').read_text());plan['inference_backend']='tensor'
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
report=dict(scope='Public RGB/proprioception replay; private positions are offline evaluation only',checkpoint=plan['checkpoint'],rows=[],environment_actions=0,optimizer_updates=0)
def val(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist() if x.numel()<100 else {'shape':list(x.shape)}
    if isinstance(x,dict):return {k:val(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [val(v) for v in x]
    return x
def save(phase,**kw):
    (D/'H10_OBSERVER_STATUS.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw),indent=2))
    p=D/'H10_OBSERVER_REPLAY.json';q=p.with_suffix('.pending');q.write_text(json.dumps(report,indent=2));q.replace(p)
try:
    previous=None;policy.reset(2026112101);history=job/'seed2026112101'
    for path in sorted(history.glob('public-observation-*.pt')):
        frame=int(path.stem.split('-')[-1]);save('replaying_contact_observation',frame=frame)
        raw=torch.load(path,map_location='cpu',weights_only=True);o=policy.PublicObservation.from_dict(raw,512)
        policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        row=dict(frame=frame,geometry_valid=val(b.geometry_valid),fresh=val(b.fresh_geometry_valid),velocity_valid=val(b.velocity_valid),
            confidence=val(b.object_confidence),measurement_age=val(b.object_measurement_age_steps),visibility=val(b.visibility_logits.sigmoid()),
            estimated_position_m=val(b.physical.object_position_m),estimated_gaps_m=val(model.physics.gaps_and_normals(b.physical)[0]),
            contact_rejection=val(policy._contact_RGB_observer['records'][-1:]),support_filter=val(policy._support_RGB_geometry['records'][-1:]),
            world_prior=val(getattr(model,'last_world_prior_observation_audit',{})))
        private=history/'native/2026112101'/('private-initial-diagnostic.json' if frame==0 else 'private-control-%03d.json'%frame)
        if private.exists():
            truth=json.loads(private.read_text());estimated=b.physical.object_position_m[0].detach().cpu().tolist()
            row['offline_error_xyz_um']=[(v-w)*1e6 for v,w in zip(estimated,truth['object_position_m'])]
        report['rows'].append(row);previous=b;save('observation_recorded',frame=frame)
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
