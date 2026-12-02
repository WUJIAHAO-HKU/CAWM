"""Enforce the exact zero-load Coulomb-cone apex after the coupled solve.

With zero normal and cohesive load the admissible tangent impulse is exactly
zero. Small null-space reconstruction residues must be removed together with
their linear/angular momentum contribution before the residual model sees them.
No positive load, force cap, tolerance or iteration count is changed.
"""
import torch


def canonicalize_unloaded_tangents(cfg,normal,lever,normal_j,drive_j,tangent_j,
                                 attraction,velocity,omega):
    unloaded=((normal_j+drive_j)==0)&attraction.eq(0).all(-1)
    corrected=torch.where(unloaded[...,None],torch.zeros_like(tangent_j),tangent_j)
    delta=(corrected-tangent_j)/cfg.mass_kg
    velocity=velocity+delta.sum(1)
    side=2*cfg.cube_half_side_m
    omega=omega+6*torch.cross(lever,delta,dim=-1).sum(1)/(side*side)
    audit=dict(unloaded_contacts=unloaded.detach(),
               original_tangent_per_mass=(tangent_j/cfg.mass_kg).detach(),
               removed_tangent_per_mass=(-delta).detach())
    return velocity,omega,corrected,audit
