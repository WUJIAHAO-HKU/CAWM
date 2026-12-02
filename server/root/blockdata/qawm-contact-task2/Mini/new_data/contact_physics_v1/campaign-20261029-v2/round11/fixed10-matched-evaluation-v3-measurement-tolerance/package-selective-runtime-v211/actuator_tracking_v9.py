"""Predict continued finger tracking of a held target, using declared telemetry."""
from pathlib import Path
from types import MethodType
import hashlib,inspect

def install(physics):
    from continuous_position import ContinuousPositionMixin
    original=ContinuousPositionMixin._actuator_step
    source=inspect.getsource(original)
    source=__import__('textwrap').dedent(source)
    anchor='dq=(free_spacing-old_spacing)/2'
    assert source.count(anchor)==1
    source=source.replace(anchor,'dq=(free.commanded_aperture_m*.5-q).mean(-1)')
    source=source.replace('super()._actuator_step(state,action,dt)',
        'super(ContinuousPositionMixin,self)._actuator_step(state,action,dt)')
    namespace=dict(original.__globals__);exec(compile(source,'<qawm-persistent-actuator-target-v9>','exec'),namespace)
    physics._actuator_step=MethodType(namespace['_actuator_step'],physics)
    return dict(schema='qawm-persistent-prismatic-target-tracking-v9',
        target='declared commanded aperture /2',tracking_error='target minus actual public finger joint q',
        original_speed_stroke_force_limits_retained=True,no_contact_truth_or_scripted_grasp=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
