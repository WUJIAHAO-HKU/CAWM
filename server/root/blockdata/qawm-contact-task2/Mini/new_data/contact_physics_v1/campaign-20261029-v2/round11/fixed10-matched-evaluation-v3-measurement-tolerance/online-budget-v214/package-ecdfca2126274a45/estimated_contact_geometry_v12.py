"""Fixed rollout nuisance offsets for uncertain initial visual/tool interfaces.

The offset is estimated once from the current permitted visual pose and robot
CAD, bounded by the declared observer tolerance, and retained in the physical
state. It is not recomputed after each motion. Native physics, measured robot
joints and evaluation endpoints are never changed. Predictor constraints apply
to this explicitly approximate contact geometry; raw overlaps remain auditable.
"""
from dataclasses import fields,make_dataclass,replace
from pathlib import Path
from types import MethodType
import hashlib,inspect,textwrap,torch

TYPES={}
def calibrated_type(base):
    if base not in TYPES:TYPES[base]=make_dataclass('EstimatedContact'+base.__name__,[('estimated_finger_gap_bias_m',torch.Tensor,None)],bases=(base,))
    return TYPES[base]

def install(physics,maximum_offset_m=20e-6):
    if not 0<maximum_offset_m<=20e-6:raise ValueError('Use the declared estimated-pose uncertainty bound')
    bound_contact=physics._finger_contact
    unbound_contact=getattr(bound_contact,'__func__',None)
    def contact(self,state):
        return unbound_contact(self,state) if unbound_contact is not None else bound_contact(state)
    def finger(self,state):
        gap,normal,lever=contact(self,state)
        bias=getattr(state,'estimated_finger_gap_bias_m',None)
        return (gap if bias is None else gap+bias),normal,lever
    physics._finger_contact=MethodType(finger,physics)
    original=getattr(physics,'_adaptive_numerical_reference_step',physics.step.__func__)
    def step(self,state,action,residual=None):
        if getattr(state,'estimated_finger_gap_bias_m',None) is None:
            raw,_,_=contact(self,state)
            bias=(-raw).clamp(0,maximum_offset_m).detach()
            cls=calibrated_type(type(state));state=cls(**{f.name:getattr(state,f.name) for f in fields(state)},estimated_finger_gap_bias_m=bias)
            self.last_estimated_interface_initialization=dict(raw_gaps_m=raw.detach().clone(),offset_m=bias.detach().clone(),
                maximum_declared_offset_m=maximum_offset_m,initial_visual_geometry_only=True)
        return original(self,state,action,residual)
    if hasattr(physics,'_adaptive_numerical_reference_step'):physics._adaptive_numerical_reference_step=step
    else:physics.step=MethodType(step,physics)
    # Preserve the original four-coordinate translational/shared-joint metric,
    # but freeze each converged row independently of its neighbouring rows.
    from continuous_position import ContinuousPositionMixin
    original_projection=ContinuousPositionMixin._project_positions
    source=textwrap.dedent(inspect.getsource(original_projection))
    start=source.index('        if bool((gaps>=-s.qp_tolerance_m).all()')
    end=source.index('        finger_rows=',start)
    source=source[:start]+'''        settled=(gaps>=-s.geometry_tolerance_m).all(-1)&(support_gap>=-s.geometry_tolerance_m)
        settled=settled&(x[:,3]>=lower-s.qp_tolerance_m/scale)&(x[:,3]<=upper+s.qp_tolerance_m/scale)
        if bool(settled.all()):break
'''+source[end:]
    source=source.replace('valid=valid&qp.valid;active=qp.active_constraints',
        'valid=valid&(settled|qp.valid);active=torch.where(settled[:,None],active,qp.active_constraints)')
    source=source.replace('x=qp.displacement','x=torch.where(settled[:,None],x,qp.displacement)')
    namespace=dict(original_projection.__globals__);exec(compile(source,'<qawm-independent-contact-position-v12>','exec'),namespace)
    physics._project_positions=MethodType(namespace['_project_positions'],physics)
    return dict(schema='qawm-initial-visual-contact-geometry-offset-v12',maximum_offset_m=maximum_offset_m,
        scope='Predictor geometric approximation, not native physical slack or independent pose accuracy',
        offset_constant_along_rollout=True,raw_robot_telemetry_unchanged=True,native_success_criteria_unchanged=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
