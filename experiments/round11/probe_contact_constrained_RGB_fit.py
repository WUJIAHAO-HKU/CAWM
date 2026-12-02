"""Can the actual failed RGB measurement be reconciled with known tool CAD?

This isolated position-only feasibility probe does not modify model estimates,
labels, validity flags, training or actions. It uses current RGB pixels, public
robot geometry and the visually estimated orientation, with the original3px
per-view bound. Its result is not a deployed observer or a pose accuracy claim.
"""
from pathlib import Path
from dataclasses import fields,replace
import hashlib,json,os,sys,time,traceback
import numpy as np
import torch
from scipy.optimize import minimize

D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(D/'package'))
torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
state=dict(phase='construct_public_CAD_and_RGB_position_probe',pid=os.getpid(),GPU_jobs_started=0,
    optimizer_updates=0,executed_actions=0,contact_truth_used=False,validity_flags_promoted=False,
    original_reprojection_limit_px=3.,deployment_admitted=False)
def save(**v):
    state.update(v,epoch=time.time());p=D/'RGB_CONTACT_FIT.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'RGB_CONTACT_FIT.json')
save()
try:
    policy=DiagnosticPolicy(json.loads((D/'CPU-proof-plan.json').read_text()),device='cpu')
    root=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
    raw=torch.load(root/'public-observation-000.pt',map_location='cpu',weights_only=True)
    with torch.no_grad():prototype=policy.model.observe(policy.PublicObservation.from_dict(raw,512),initial_velocity_is_known_zero=True)
    saved_path=R/'native-v32-public-progress-v1/final-public-belief.pt'
    saved=torch.load(saved_path,map_location='cpu',weights_only=True)
    physical=type(prototype.physical)(**saved['physical'])
    belief=type(prototype)(**dict(saved,physical=physical))
    raw=torch.load(root/'public-observation-026.pt',map_location='cpu',weights_only=True)
    observation=policy.PublicObservation.from_dict(raw,512)
    pixels=belief.keypoint_pixels[0,:,0].double().numpy()
    intrinsic=observation.intrinsic[0].double().numpy()
    camera=observation.camera_to_world[0].double().numpy()
    base=physical.object_position_m[0].double().numpy()
    initial_gap=policy.model.physics.gaps_and_normals(physical)[0][0].detach().numpy()*1e6
    diagnosis=json.loads((D/'FIRST_CONTROL_DIAGNOSIS.json').read_text())
    assert np.max(np.abs(initial_gap-np.array(diagnosis['initial_gaps_m'][0])*1e6))<.001
    cache={}
    def gaps(delta):
        key=tuple(np.asarray(delta,dtype=np.float64))
        if key not in cache:
            pos=torch.as_tensor(base+np.asarray(delta)*1e-6,dtype=physical.object_position_m.dtype)[None]
            with torch.no_grad():
                value=policy.model.physics.gaps_and_normals(replace(physical,object_position_m=pos))[0][0]
            cache[key]=value.double().numpy()*1e6
        return cache[key]
    def projection(delta):
        point=base+np.asarray(delta)*1e-6
        local=np.einsum('vji,vj->vi',camera[:,:3,:3],point[None]-camera[:,:3,3])
        h=np.einsum('vij,vj->vi',intrinsic,local)
        return h[:,:2]/h[:,2:3],local[:,2]
    def errors(delta):return np.linalg.norm(projection(delta)[0]-pixels,axis=-1)
    def objective(delta):
        err=projection(delta)[0]-pixels
        return float((err*err).sum()+.01*np.square(delta).sum())
    def geometry_constraint(delta):return gaps(delta)-.02
    def pixel_constraint(delta):return 9.-np.square(errors(delta))
    def central(function,x):
        step=.05;eye=np.eye(3)*step
        return np.stack([(np.asarray(function(x+e))-np.asarray(function(x-e)))/(2*step) for e in eye],-1)
    starts=[np.zeros(3)]
    gradient=central(gaps,starts[0]);active=initial_gap<.02
    if active.any():
        starts.append(np.linalg.lstsq(gradient[active],.04-initial_gap[active],rcond=None)[0])
    save(phase='solve_RGB_reprojection_and_CAD_constraints',initial_gap_um=initial_gap.tolist(),
         original_reprojection_error_px=errors(starts[0]).tolist(),saved_public_belief_sha256=hashlib.sha256(saved_path.read_bytes()).hexdigest())
    results=[]
    for start in starts:
        fit=minimize(objective,np.clip(start,-10,10),method='SLSQP',
          jac=lambda x:central(objective,np.asarray(x)),
          bounds=[(-10.,10.)]*3,
          constraints=[dict(type='ineq',fun=geometry_constraint,jac=lambda x:central(geometry_constraint,np.asarray(x))),
                       dict(type='ineq',fun=pixel_constraint,jac=lambda x:central(pixel_constraint,np.asarray(x)))],
          options=dict(maxiter=80,ftol=1e-9,disp=False))
        delta=fit.x;pixel,depth=projection(delta);gap=gaps(delta)
        feasible=bool(np.isfinite(delta).all() and (gap>=0).all() and (errors(delta)<=3.).all()
                      and (depth>0).all() and (pixel>=0).all() and (pixel<512).all())
        results.append(dict(optimizer_success=bool(fit.success),optimizer_message=str(fit.message),iterations=int(fit.nit),
          delta_um=delta.tolist(),correction_norm_um=float(np.linalg.norm(delta)),objective=objective(delta),
          resulting_gap_um=gap.tolist(),resulting_reprojection_error_px=errors(delta).tolist(),point_m=(base+delta*1e-6).tolist(),
          geometrically_and_visually_feasible=feasible))
        save(results=results,geometry_queries=len(cache))
    admitted=[r for r in results if r['geometrically_and_visually_feasible']]
    save(phase='feasible_current_RGB_contact_position_exists' if admitted else 'no_position_only_solution_found_with_original3px_gate',
         best=min(admitted,key=lambda r:r['objective']) if admitted else None,
         scope='Existence check only; no observer/graph/velocity state or task outcome changed. Failure does not prove infeasibility of every joint pose hypothesis.')
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
