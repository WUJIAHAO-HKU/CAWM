"""Run the complete new observer on the existing public development prefix."""
from pathlib import Path
import json,os,sys,time,traceback,signal
import torch
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(D/'package'));torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
from contact_consistent_rgb_observer_candidate import install
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Contact-consistent RGB replay wall bound')))
signal.alarm(1800)
state=dict(phase='construct_complete_contact_consistent_observer_candidate',pid=os.getpid(),GPU_jobs_started=0,
    optimizer_updates=0,executed_actions=0,formal_Task2_SR=None,rows=[],deployment_admitted=False)
def save(**v):
    state.update(v,epoch=time.time());p=D/'CONTACT_OBSERVER.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'CONTACT_OBSERVER_REPLAY.json')
def value(x):return x.detach().cpu().tolist() if torch.is_tensor(x) else x
save()
try:
    policy=DiagnosticPolicy(json.loads((D/'CPU-proof-plan.json').read_text()),device='cpu')
    receipt=install(policy.model,tracker=policy._temporal_RGB_tracker)
    root=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
    belief=None;rows=[]
    with torch.no_grad():
        for frame in range(27):
            observation=policy.PublicObservation.from_dict(torch.load(root/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True),512)
            policy._observability.update(observation);save(phase='actual_public_RGB_history_with_unmodified_full_world_prior',started_frame=frame,rows=rows)
            belief=policy.model.observe(observation,belief,initial_velocity_is_known_zero=(frame==0))
            gap=policy.model.physics.gaps_and_normals(belief.physical)[0]
            audit=policy.model.last_world_prior_observation_audit
            row=dict(frame=frame,geometry_valid=value(belief.geometry_valid),velocity_valid=value(belief.velocity_valid),
                fresh_geometry_valid=value(belief.fresh_geometry_valid),object_confidence=value(belief.object_confidence),
                estimated_object_position_m=value(belief.physical.object_position_m),
                estimated_object_quaternion_wxyz=value(belief.physical.object_quaternion_wxyz),
                current_estimated_CAD_gaps_m=value(gap),contact_gate=receipt['records'][-1],
                world_prior={k:value(v) for k,v in audit.items()})
            rows.append(row);save(rows=rows)
    from dataclasses import asdict
    torch.save(asdict(belief.detach()),D/'contact-consistent-final-public-belief.pt')
    save(phase='completed_actual_public_prefix_with_contact_gate',frames=len(rows),rows=rows,
         final_geometry_and_velocity_valid=bool(belief.geometry_valid.all() and belief.velocity_valid.all()),
         original_physics_and_confidence_lifetime_unchanged=True,
         actual_rejected_current_measurements=sum(bool(r['contact_gate']['rejected_current_RGB_pose'][0][0]) for r in rows),
         scope='Observer candidate development replay only; no native actions, successful grasp or independent-test result')
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
