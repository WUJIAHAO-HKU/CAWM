"""One fixed public validation H1 tensor/capture equivalence, not a benchmark."""
import argparse,json,os
from pathlib import Path
from evaluation_contract import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());a.output.mkdir(parents=True,exist_ok=True)
    if os.environ.get('QAWM_EVALUATION_LEASE_OWNER')!='1':raise RuntimeError('Exclusive lease required')
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch,dataclasses
    from policy_package import FloatPolicyPackage
    from qualification_worker import load_public_reference
    local=dict(plan,inference_backend='tensor');package=FloatPolicyPackage(local,device='cuda:0',qualification_only=True)
    data=load_public_reference(plan,'validation_ready');episode=data.episodes[0]
    from Mini.contact_physics_v1.native_model.contracts import PublicObservation
    from integrated_entry import prepare_integrated_model
    belief=None
    with torch.no_grad():
        for t in range(4):
            obs=PublicObservation(**{k:v[t:t+1].to('cuda:0') for k,v in episode['raw']['observations'].items()})
            belief=package.model.observe(obs,belief,initial_velocity_is_known_zero=False)
        actions=episode['raw']['actions'][3:4][None].to('cuda:0')
        try:
            eager=package.model.imagine(belief.detach(),actions)
            prepare_integrated_model(package.model,backend='cudagraph',compile_geometry=False,strict=False,observer_source=None)
            capture=package.model.imagine(belief.detach(),actions)
            keys=['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s','reward','step_validity']
            same={k:torch.equal(getattr(eager,k),getattr(capture,k)) for k in keys}
            report=dict(complete=all(same.values()),phase='complete' if all(same.values()) else 'needs_backend_qualification',
                exact_same=same,absolute_max={k:float((getattr(eager,k).float()-getattr(capture,k).float()).abs().max()) for k in keys},
                eager_valid=eager.step_validity.cpu().tolist(),capture_valid=capture.step_validity.cpu().tolist())
        except Exception as error:report=dict(complete=False,phase='needs_backend_qualification',error=repr(error))
    report.update(scope='one fixed first701 four-frame history, actual recorded first H1 action; numerical gate only',
         checkpoint_sha256=plan['checkpoint']['sha256'],runtime_sha256=plan['runtime']['sha256'],SDK_started=False,
         optimizer_updates=0,neural_parameters_changed=False,physics_microsteps_or_iterations_changed=False)
    atomic_json(a.output/'status.json',report)

if __name__=='__main__':main()
