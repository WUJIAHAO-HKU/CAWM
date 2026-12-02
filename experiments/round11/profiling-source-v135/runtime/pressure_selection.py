"""Permutation-invariant secondary pressure convention for rigid floor contact.

After the unilateral velocity projection, retain exactly its normalized normal
resultant b=(Jz/m, Lx/(m*side), Ly/(m*side)). Among nonnegative impulses on
zero-slack floor constraints choose min 0.5*sum((Ji/m)**2). Equal point weights
declare equal compliance; this does not claim identified physical compliance.
No friction cone, primary normal projection, timestep or iteration is relaxed.
"""
import torch


def prepare_pressure_geometry(normalized_lever):
    r = normalized_lever.double()
    # All 256 supports, including no contact, in parallel rather than Python
    # active-set loops. Empty support is required for a separating floor.
    ids = torch.arange(256, device=r.device)
    bits = torch.arange(8, device=r.device)
    mask = ((ids[:, None] >> bits) & 1).to(r.dtype)
    n = mask.sum(-1).clamp_min(1)
    xy = torch.stack((r[..., 1], -r[..., 0]), -1)
    mean = torch.einsum('sn,bni->bsi', mask, xy) / n[None, :, None]
    centered = xy[:, None] - mean[:, :, None]
    centered = centered * mask[None, :, :, None]
    cov = torch.einsum('bsni,bsnj->bsij', centered, centered)
    aa, bb, dd = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    trace = aa + dd
    det = aa * dd - bb.square()
    # Dimensionless geometry rank test, evaluated in float64. Rank-one and
    # rank-zero supports use their exact analytic Moore-Penrose inverse.
    rank2 = det > 1e-12 * trace.clamp_min(1).square()
    rank1 = (~rank2) & (trace > 1e-12)
    safe_det = torch.where(rank2, det, torch.ones_like(det))
    inverse2 = torch.stack((dd, -bb, -bb, aa), -1).reshape(*cov.shape) / safe_det[..., None, None]
    safe_trace = torch.where(rank1, trace, torch.ones_like(trace))
    inverse1 = cov / safe_trace[..., None, None].square()
    inverse = torch.where(rank2[..., None, None], inverse2,
                          torch.where(rank1[..., None, None], inverse1, torch.zeros_like(cov)))
    slope = torch.einsum('bsni,bsij->bsnj', centered, inverse)
    first = mask[None] / n[None, :, None] - (slope * mean[:, :, None]).sum(-1)
    mapping = torch.cat((first[..., None], slope), -1)
    a = torch.cat((torch.ones_like(xy[..., :1]), xy), -1)
    return a, mask.bool(), mapping


def secondary_pressure(resultant, projected_velocity, bias, pack):
    """Return [B,8] j=J/m and valid[B], without a CPU branch or linalg call.

    Velocity slack and impulse/mass are both m/s. The absolute 1e-10 m/s
    tolerance is the original primary floor QP tolerance; normalized moments
    use the same unit through the declared side-length scaling.
    """
    dtype = resultant.dtype
    b = resultant.double(); y = projected_velocity.double(); bias = bias.double()
    a, support, mapping = pack
    slack = torch.einsum('bni,bi->bn', a, y) + bias
    active = slack.abs() <= 1e-10
    algebraic = torch.einsum('bsni,bi->bsn', mapping, b)
    lam = algebraic.clamp_min(0)
    reconstructed = torch.einsum('bni,bsn->bsi', a, lam)
    # Only roundoff-negative candidates are eligible. Project those values to
    # zero, then independently recheck the complete resultant after projection.
    # This gives actual nonnegative pressures with the original dimensional
    # tolerance; it is never a force/velocity clipping heuristic.
    good = ((~support[None]) | active[:, None]).all(-1)
    good = good & (algebraic.amin(-1) >= -1e-10)
    good = good & ((reconstructed - b[:, None]).abs().amax(-1) <= 1e-10)
    cost = lam.square().sum(-1)
    cost = torch.where(good, cost, torch.full_like(cost, float('inf')))
    index = cost.argmin(-1)
    selected = lam.gather(1, index[:, None, None].expand(-1, 1, 8)).squeeze(1)
    valid = torch.isfinite(cost.gather(1, index[:, None])).squeeze(1)
    return selected.to(dtype), valid
