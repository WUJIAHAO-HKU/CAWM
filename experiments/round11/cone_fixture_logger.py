"""Capture the first rejected analytic baseline loads without altering math."""
import dataclasses
import json
from pathlib import Path
import torch


def install(physics, output):
    import load_aware_residual
    original=load_aware_residual.load_aware_proposal
    output=Path(output)
    captured=[]

    def proposal(**kwargs):
        result=original(**kwargs)
        if len(captured)<6 and not bool(result['baseline_cone_feasible'].all()):
            name='GPU-rejected-cone-%02d.pt'%len(captured)
            inputs={k:(v.detach().cpu().clone() if torch.is_tensor(v)
                       else dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v)
                    for k,v in kwargs.items()}
            torch.save(inputs,output/name)
            c=kwargs['limits'];n=kwargs['base_normal_impulse_n_s']/c.mass_kg
            t=kwargs['base_tangent_impulse_n_s']/c.mass_kg
            a=kwargs['cohesive_impulse_n_s']/c.mass_kg
            radius=kwargs['mu']*(n+a);length=t.norm(dim=-1)
            captured.append(dict(fixture=name,baseline_feasible=result['baseline_cone_feasible'].detach().cpu().tolist(),
                normal_per_mass=n.detach().cpu().tolist(),
                friction_violation_per_mass=(length-radius).detach().cpu().tolist(),
                residual_cone_roundoff=(torch.finfo(n.dtype).eps*32*(length+radius.abs())).detach().cpu().tolist(),
                baseline_cone_roundoff=physics.last_pressure_audit['cone_tolerance_over_mass_m_s'].detach().cpu().tolist(),
                baseline_pressure_feasible=physics.last_pressure_audit['feasible'].detach().cpu().tolist(),
                source='Actual GPU model-predicted contact impulses; no native simulation truth',
                math_or_gradient_changed=False))
            path=output/'GPU_REJECTED_CONES.json';temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(captured,indent=2));temp.replace(path)
        return result

    load_aware_residual.load_aware_proposal=proposal
