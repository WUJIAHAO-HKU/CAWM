"""CUDA-capturable exhaustive projection; no neural or contact-model changes.

For a symmetric Gram matrix G, lambda_min(G)>eps is equivalent to positive
definiteness of G-eps*I. cholesky_ex checks the latter without a CPU sync.
The actual linear solve uses G, never G-eps*I or a regularized metric.
Numerical equivalence must be qualified separately before deployment.
"""
import itertools
import torch

_INDEX_CACHE = {}


def minimum_metric_projection_tensors(A, b, inverse_metric, feasibility_tolerance):
    batch, constraints, dimension = A.shape
    aa, bb = A.double(), b.double()
    w = inverse_metric.double()
    row_scale = (aa.square() * w).sum(-1).sqrt()
    an, bn = aa / row_scale[..., None], bb / row_scale
    key = (constraints, dimension, A.device)
    if key not in _INDEX_CACHE:
        # Warmup materializes read-only combinatorial constants before capture.
        _INDEX_CACHE[key] = tuple(torch.tensor(tuple(itertools.combinations(range(constraints), size)),
            device=A.device, dtype=torch.long) for size in range(1, min(constraints, dimension)+1))
    indices_by_size = _INDEX_CACHE[key]
    candidates = [aa.new_zeros(batch, 1, dimension)]
    costs = [torch.where((-bb).amin(-1) >= -feasibility_tolerance,
                        aa.new_zeros(batch), aa.new_full((batch,), float('inf')))[:, None]]
    masks = [torch.zeros(batch, 1, constraints, device=A.device, dtype=torch.bool)]
    for size in range(1, min(constraints, dimension) + 1):
        indices = indices_by_size[size-1]
        active, rhs = an[:, indices], bn[:, indices]
        gram = (active * w) @ active.transpose(-1, -2)
        eye = torch.eye(size, device=A.device, dtype=gram.dtype)
        _, rank_info = torch.linalg.cholesky_ex((gram + gram.transpose(-1, -2)) * .5
                                               - 1e-12 * eye, check_errors=False)
        rank_ok = rank_info == 0
        safe = torch.where(rank_ok[..., None, None], gram, eye)
        multiplier, solve_info = torch.linalg.solve_ex(safe, rhs[..., None], check_errors=False)
        lam = multiplier.squeeze(-1)
        trial = (active * lam[..., None]).sum(-2) * w
        residual = torch.einsum('bkd,bcd->bkc', trial, aa) - bb[:, None]
        feasible = rank_ok & (solve_info == 0) & (lam.amin(-1) >= -1e-11)
        feasible &= residual.amin(-1) >= -feasibility_tolerance
        cost = .5 * (trial.square() / w).sum(-1)
        costs.append(torch.where(feasible, cost, torch.full_like(cost, float('inf'))))
        candidates.append(trial)
        mask = torch.zeros(len(indices), constraints, device=A.device, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        masks.append(mask[None].expand(batch, -1, -1))
    all_cost = torch.cat(costs, 1)
    pick = all_cost.argmin(-1)
    cost = all_cost.gather(1, pick[:, None]).squeeze(1)
    valid = torch.isfinite(cost)
    selected = torch.cat(candidates, 1).gather(1, pick[:, None, None].expand(-1, 1, dimension)).squeeze(1)
    selected = torch.where(valid[:, None], selected, torch.zeros_like(selected))
    active = torch.cat(masks, 1).gather(1, pick[:, None, None].expand(-1, 1, constraints)).squeeze(1)
    violation = (bb - torch.einsum('bcd,bd->bc', aa, selected)).clamp_min(0).amax(-1)
    return selected.to(A.dtype), valid, active, violation.to(A.dtype), cost.to(A.dtype)


class CapturedPositionQP:
    def __init__(self, reference, result_type, graph_class):
        self.reference = reference
        self.result_type = result_type
        self.graph = graph_class(minimum_metric_projection_tensors, max_shapes=8)
        self.calls = 0
        self.fallback_calls = 0

    def __call__(self, A, b, inverse_metric, *, feasibility_tolerance=1e-11):
        if torch.is_grad_enabled() or not A.is_cuda or A.shape[1] != 5:
            self.fallback_calls += 1
            return self.reference(A, b, inverse_metric, feasibility_tolerance=feasibility_tolerance)
        if A.ndim != 3 or b.shape != A.shape[:2] or A.shape[2] != 7:
            raise ValueError('Expected five-constraint, seven-DOF position QP')
        self.calls += 1
        result = self.graph(A, b, inverse_metric, float(feasibility_tolerance))
        return self.result_type(*result)
