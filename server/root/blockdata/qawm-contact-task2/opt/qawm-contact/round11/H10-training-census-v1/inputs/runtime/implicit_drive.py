"""Implicit unilateral capped normal springs in mass-normalized impulse units.

This is an independent candidate. The deployed v4 and AD training stay frozen.
e is the strain at the beginning of the contact solve, never an explicitly
advanced strain. Normal boundary speed enters relative_velocity exactly once.
"""
import torch
from tiny_qp_tensors import prepare_finger_geometry,finger_normal_prepared


def implicit_drive(matrix,relative_normal_velocity,gap,compression,touching,
                   *,mass_kg,stiffness_n_m,max_force_n,dt_s):
    """Return j=J/m and validity for two springs sharing object inertia.

    0<=j<=Fmax*dt/m, beta=m/(k*dt^2),
    min .5*j^T(W+beta*I)j+(vn+gap_+/dt-e/dt)^T*j.
    No learned contact gate and no velocity clipping are introduced.
    """
    if dt_s<=0 or mass_kg<=0 or stiffness_n_m<0 or max_force_n<0:
        raise ValueError('Invalid declared spring/material timestep')
    if matrix.shape!=(*gap.shape,2) or gap.shape!=relative_normal_velocity.shape or compression.shape!=gap.shape or touching.shape!=gap.shape:
        raise ValueError('Expected W[B,2,2] and normal arrays[B,2]')
    if stiffness_n_m==0 or max_force_n==0:
        return torch.zeros_like(gap),torch.ones(len(gap),device=gap.device,dtype=torch.bool)
    beta=mass_kg/(stiffness_n_m*dt_s*dt_s)
    # Keep the small compliance on the same float64 local-QP path as the
    # inverse. Otherwise a long-step beta can disappear next to W in FP32.
    regularized=matrix.double()+torch.eye(2,device=matrix.device,dtype=torch.float64)*beta
    residual=relative_normal_velocity+gap.clamp_min(0)/dt_s-compression.clamp_min(0)/dt_s
    upper=gap.new_full(gap.shape,max_force_n*dt_s/mass_kg)*touching.to(gap.dtype)
    return finger_normal_prepared(prepare_finger_geometry(regularized),residual,upper)


def capped_spring_potential(compression,stiffness_n_m,max_force_n):
    """Integral of clip(k*e_+,0,Fmax), in joules; includes saturation energy."""
    if stiffness_n_m<=0:return torch.zeros_like(compression)
    e=compression.clamp_min(0);limit=max_force_n/stiffness_n_m
    return .5*stiffness_n_m*e.clamp_max(limit).square()+max_force_n*(e-limit).clamp_min(0)
