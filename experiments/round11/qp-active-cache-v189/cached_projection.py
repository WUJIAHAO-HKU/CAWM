"""Inference-only active-set reuse with a fresh KKT certificate on every call.

The cache proposes constraint indices, never a displacement or physical state.
All constraints and multipliers are rechecked using the current A, b and metric.
Uncertified rows use the original solver. Gradient-enabled calls bypass the cache.
"""
import torch


def cached_projection(reference, result_type=None):
    cache = {}
    stats = dict(calls=0, rows=0, zero_rows=0, certified_rows=0,
                 fallback_rows=0, gradient_calls=0)
    if result_type is None:
        result_type = reference.__globals__['PositionQPResult']

    def solve(A, b, inverse_metric, *, feasibility_tolerance=1e-11):
        if torch.is_grad_enabled():
            stats['gradient_calls'] += 1
            return reference(A, b, inverse_metric,
                             feasibility_tolerance=feasibility_tolerance)
        if A.ndim != 3 or b.shape != A.shape[:2]:
            raise ValueError('Expected A[B,C,D], b[B,C]')
        batch, constraints, dimension = A.shape
        if constraints > 13 or dimension > 7:
            raise ValueError('Unexpected projection dimensions')
        aa, bb = A.double(), b.double()
        w = torch.as_tensor(inverse_metric, device=A.device, dtype=torch.float64)
        if w.ndim != 1 or w.numel() != dimension or not bool(torch.isfinite(w).all() and (w > 0).all()):
            raise ValueError('Fixed strictly positive metric is required')
        scales = (aa.square() * w).sum(-1).sqrt()
        if not bool((scales > 0).all()):
            raise ValueError('Zero constraint row')
        an, bn = aa / scales[..., None], bb / scales
        key = (tuple(A.shape), A.device, A.dtype)
        mask = cache.get(key)
        zero = (-bb).amin(-1) >= -feasibility_tolerance
        selected = aa.new_zeros(batch, dimension)
        active = torch.zeros(batch, constraints, device=A.device, dtype=torch.bool)
        cost = aa.new_zeros(batch)
        certified = zero.clone()
        stats['calls'] += 1
        stats['rows'] += batch
        stats['zero_rows'] += int(zero.sum())
        if mask is not None:
            # Inactive rows become identity rows in the small linear system.
            # The active block is identical to the normalized reference system.
            rows = an * mask[..., None]
            gram = (rows * w) @ rows.transpose(-1, -2)
            gram = gram + torch.diag_embed((~mask).to(gram.dtype))
            eigen = torch.linalg.eigvalsh((gram + gram.transpose(-1, -2)) * .5)
            rank_ok = eigen[:, 0] > 1e-12
            safe = torch.where(rank_ok[:, None, None], gram,
                               torch.eye(constraints, device=A.device, dtype=gram.dtype))
            lam = torch.linalg.solve(safe, (bn * mask)[..., None]).squeeze(-1)
            trial = (rows * lam[..., None]).sum(-2) * w
            residual = torch.einsum('bcd,bd->bc', aa, trial) - bb
            accepted = (~zero) & rank_ok & (lam.amin(-1) >= -1e-11)
            accepted &= (residual.amin(-1) >= -feasibility_tolerance)
            accepted &= torch.isfinite(trial).all(-1) & torch.isfinite(lam).all(-1)
            selected = torch.where(accepted[:, None], trial, selected)
            active = torch.where(accepted[:, None], mask, active)
            cost = torch.where(accepted, .5 * (trial.square() / w).sum(-1), cost)
            certified |= accepted
            stats['certified_rows'] += int(accepted.sum())
        missing = ~certified
        valid = certified.clone()
        if bool(missing.any()):
            fallback = reference(A[missing], b[missing], inverse_metric,
                                 feasibility_tolerance=feasibility_tolerance)
            selected[missing] = fallback.displacement.double()
            active[missing] = fallback.active_constraints
            cost[missing] = fallback.metric_cost.double()
            valid[missing] = fallback.valid
            stats['fallback_rows'] += int(missing.sum())
        # Cache only the last indices for this batch shape; no scene state is kept.
        cache[key] = active.clone()
        violation = (bb - torch.einsum('bcd,bd->bc', aa, selected)).clamp_min(0).amax(-1)
        return result_type(selected.to(A.dtype), valid, active,
                           violation.to(A.dtype), cost.to(A.dtype))

    solve.statistics = stats
    solve.clear = cache.clear
    return solve
