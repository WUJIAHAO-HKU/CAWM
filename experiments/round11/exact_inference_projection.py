"""Inference-only identity certificate for an already-feasible normal QP.

The original projection objective is nonnegative. If the input itself satisfies
the original feasibility test, its zero objective is globally minimal. No active
set enumeration is needed to return that same physical state at inference.
Training retains the reference KKT branch and its full derivative unchanged.
"""
import math
import torch


def install():
    import normal_feasibility
    from floor_projection_reference import floor_normal_project
    original = normal_feasibility.normal_project
    counters = dict(calls=0, certified_identity_rows=0, certified_floor_rows=0, reference_rows=0)

    def project(velocity, omega, *, gap, normal, lever, boundary, side, dt):
        if torch.is_grad_enabled():
            return original(velocity, omega, gap=gap, normal=normal, lever=lever,
                            boundary=boundary, side=side, dt=dt)
        B, N = gap.shape
        y = torch.cat((velocity, omega * side), -1)
        A = torch.cat((normal, torch.cross(lever / side, normal, dim=-1)), -1)
        boundary_dot = (normal * boundary).sum(-1)
        bias = gap.clamp_min(0) / dt - boundary_dot
        margin = torch.einsum('bnd,bd->bn', A, y) + bias
        eps = torch.finfo(y.dtype).eps
        gamma = (32 * 6 * eps) / (1 - 32 * 6 * eps)
        bound = gamma * (torch.einsum('bnd,bd->bn', A.abs(), y.abs())
                         + gap.clamp_min(0) / dt + boundary_dot.abs())
        identity = (margin >= -bound).all(-1) & torch.isfinite(y).all(-1)
        counters['calls'] += 1
        counters['certified_identity_rows'] += int(identity.sum())
        indices = (~identity).nonzero(as_tuple=False).flatten()
        # Preserve the reference's scale/unscale arithmetic as well as its
        # mathematical minimizer, including FP32 rounding of angular velocity.
        v, w = y[:, :3].clone(), y[:, 3:] / side
        added = gap.new_zeros(B, N)
        valid = torch.ones(B, dtype=torch.bool, device=gap.device)
        # -1 explicitly records that a derivative-defining active basis was
        # unnecessary and was not enumerated for certified inference rows.
        audit = dict(valid=valid, active_basis_rank=torch.full((B,), -1, dtype=torch.long, device=y.device),
                     candidate_count=0, selected_basis_candidate=torch.full((B,), -1, dtype=torch.long, device=y.device),
                     normal_velocity_margin=margin.clone(), added_normal_per_mass=added,
                     cost=y.new_zeros(B), original_normal_velocity_margin=margin,
                     arithmetic_bound_m_s=bound.clone(),
                     zero_cost_selected_max_independent_span=torch.zeros_like(identity),
                     inference_identity_certificate=identity,
                     boundary_semantics='Reference KKT derivatives retained during training; inference returns certified zero-cost minimizer')
        if len(indices):
            # Eight substrate normals span only (vz, wx, wy). Solve that exact
            # rank-three subproblem, then certify ALL ten original constraints.
            # Strictly slack finger rows have zero KKT multipliers and cannot
            # alter the reference optimum or its active-basis tie ordering.
            floor_normals = normal[indices, 2:]
            is_floor = (floor_normals[..., :2] == 0).all() and (floor_normals[..., 2] == 1).all()
            if bool(is_floor):
                fv, fw, fa, fok, floor_audit = floor_normal_project(
                    velocity[indices], omega[indices], gap=gap[indices, 2:], normal=normal[indices, 2:],
                    lever=lever[indices, 2:], boundary=boundary[indices, 2:], side=side, dt=dt)
                fy = torch.cat((fv, fw * side), -1)
                full_margin = torch.einsum('bnd,bd->bn', A[indices], fy) + bias[indices]
                full_bound = gamma * (torch.einsum('bnd,bd->bn', A[indices].abs(),
                                                   y[indices].abs() + (fy - y[indices]).abs())
                                      + gap[indices].clamp_min(0) / dt + boundary_dot[indices].abs())
                accept = fok & (full_margin >= -full_bound).all(-1) & (full_margin[:, :2] > full_bound[:, :2]).all(-1)
                selected = indices[accept]
                if len(selected):
                    v[selected], w[selected] = fv[accept], fw[accept]
                    added[selected, 2:] = fa[accept]
                    audit['normal_velocity_margin'][selected] = full_margin[accept]
                    audit['arithmetic_bound_m_s'][selected] = full_bound[accept]
                    audit['arithmetic_bound_m_s'][selected, 2:] = floor_audit['arithmetic_bound_m_s'][accept]
                    audit['cost'][selected] = floor_audit['cost'][accept]
                    audit['active_basis_rank'][selected] = floor_audit['active_basis_rank'][accept]
                    counters['certified_floor_rows'] += len(selected)
                indices = indices[~accept]
        if len(indices):
            counters['reference_rows'] += len(indices)
            rv, rw, ra, rok, reference_audit = original(
                velocity[indices], omega[indices], gap=gap[indices], normal=normal[indices],
                lever=lever[indices], boundary=boundary[indices], side=side, dt=dt)
            v[indices], w[indices], added[indices], valid[indices] = rv, rw, ra, rok
            audit['candidate_count'] = reference_audit['candidate_count']
            for name in ('active_basis_rank', 'selected_basis_candidate', 'normal_velocity_margin',
                         'cost', 'arithmetic_bound_m_s', 'zero_cost_selected_max_independent_span'):
                audit[name][indices] = reference_audit[name]
        return v, w, added, valid, audit

    normal_feasibility.normal_project = project
    return dict(original=original, optimized=project, counters=counters)
