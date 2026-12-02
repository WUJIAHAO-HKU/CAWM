"""Make residual-network load features independent of integration substep.

Existing weights use the original0.5msreference impulse scale. Convert live
normal/tangent/adhesion impulses to that fixed reference duration before the
NN only. The physical impulses, constraints and the runtime's dt/control
scaling of the NN correction are unchanged. No learned module is removed.
"""
from pathlib import Path
from types import MethodType
import hashlib

def install(model,reference_substep_s=.0005):
    if not 0<reference_substep_s<=model.cfg.dt_s:raise ValueError('Invalid fixed load normalization duration')
    if getattr(model,'_residual_force_normalization_v30',False):raise RuntimeError('Already installed')
    original=model.predict_control_residual
    def predict(self,context,action,live,dt):
        if not float(dt)>0:raise ValueError('Residual callback requires positive physical integration dt')
        normalized=dict(live);ratio=reference_substep_s/float(dt)
        for key in ['actual_normal_impulse_Ns','actual_tangent_impulse_world_Ns','attraction_impulse_world_Ns']:
            normalized[key]=live[key]*ratio
        return original(context,action,normalized,dt)
    model.predict_control_residual=MethodType(predict,model)
    model._residual_force_normalization_v30=True
    return dict(schema='qawm-time-invariant-residual-load-features-v30',reference_substep_s=reference_substep_s,
        impulses_converted_to_reference_duration_for_NN_only=True,physical_solver_impulses_and_limits_unchanged=True,
        callback_correction_dt_scaling_unchanged=True,neural_architecture_or_weights_changed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
