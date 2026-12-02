"""Keep SI contact geometry/solves in FP64, retaining the learned NN precision."""
from dataclasses import fields,is_dataclass,replace
from types import MethodType
from pathlib import Path
import hashlib,torch

def cast(value,dtype):
    if torch.is_tensor(value):return value.to(dtype) if value.is_floating_point() else value
    if is_dataclass(value):return replace(value,**{f.name:cast(getattr(value,f.name),dtype) for f in fields(value)})
    if isinstance(value,tuple):return tuple(cast(x,dtype) for x in value)
    return value

def install(physics):
    original=getattr(physics,'_adaptive_numerical_reference_step',physics.step.__func__)
    def reference(self,state,action,residual=None):
        dtype=state.object_position_m.dtype
        output=original(self,cast(state,torch.float64),action.to(torch.float64),residual)
        return cast(output,dtype)
    if hasattr(physics,'_adaptive_numerical_reference_step'):physics._adaptive_numerical_reference_step=reference
    else:physics.step=MethodType(reference,physics)
    return dict(schema='qawm-FP64-SI-contact-state-v8',NN_precision_changed=False,
        physical_state_and_contact_math_dtype='float64',returned_state_dtype='original NN dtype',
        physical_limits_or_validity_bits_changed=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
