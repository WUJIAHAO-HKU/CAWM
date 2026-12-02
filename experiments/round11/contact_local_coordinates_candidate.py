"""Translation-local contact arithmetic, preserving world-frame API and units.

The origin is declared support calibration, not simulator object/contact truth.
Only absolute position coordinates shift inside the physical control step;
velocities, lengths, rotations, physical limits and integration counts retain
their original values. Candidate until full-mode/AD checks are completed.
"""
from dataclasses import replace
import torch

def _shift(state,origin,sign):
    fields={}
    for name in ['object_position_m','finger_tip_m','hand_position_m','commanded_position_m']:
        value=getattr(state,name,None)
        if value is not None:
            delta=origin.reshape(len(origin),*([1]*(value.ndim-2)),3)
            fields[name]=(value.double()+sign*delta.double()).to(value.dtype)
    value=state.support_center_xy_m
    fields['support_center_xy_m']=(value.double()+sign*origin[:,:2].double()).to(value.dtype)
    for name in ['support_plane_z_m','tabletop_plane_z_m']:
        value=getattr(state,name)
        delta=origin[:,2].reshape(len(origin),*([1]*(value.ndim-1)))
        fields[name]=(value.double()+sign*delta.double()).to(value.dtype)
    return replace(state,**fields)

class ContactLocalCoordinateMixin:
    def step(self,state,*args,**kwargs):
        if not self._contact_local_coordinates_enabled:return super().step(state,*args,**kwargs)
        origin=torch.cat((state.support_center_xy_m,state.support_plane_z_m.reshape(-1,1)),-1)
        self._contact_coordinate_origin=origin.detach()
        local=_shift(state,origin,-1)
        result=super().step(local,*args,**kwargs)
        self._contact_local_coordinate_calls+=1
        return _shift(result,origin,1)

def install(physics,enabled=True):
    if not isinstance(physics,ContactLocalCoordinateMixin):
        physics.__class__=type('LocalContact'+type(physics).__name__,(ContactLocalCoordinateMixin,type(physics)),{})
        physics._contact_local_coordinate_calls=0
    physics._contact_local_coordinates_enabled=enabled
    return physics
