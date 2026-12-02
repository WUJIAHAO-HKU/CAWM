"""Bound native CUDA captures in one sequential evaluation process."""
from pathlib import Path
import weakref
import torch

MAX_GRAPHS = 8
MAX_PER_KERNEL = 2
COMMON_BATCHES = (1, 16)


def headroom_ok(device):
    free, _ = torch.cuda.mem_get_info(device)
    root = Path('/sys/fs/cgroup/memory')
    try:
        limit = int((root/'memory.limit_in_bytes').read_text())
        used = int((root/'memory.usage_in_bytes').read_text())
    except (OSError, ValueError):
        return False
    return free >= 3 * 2**30 and limit - used >= 4 * 2**30


def install(policy):
    from cuda_graph_kernel import CapturedContactKernel as Kernel
    from normal_projection_graph_candidate import GraphNormalProjection as Normal
    if getattr(Kernel, '_bounded_v213', False):
        raise RuntimeError('One executor per fresh process required')
    stats = dict(max_graphs=MAX_GRAPHS, max_per_kernel=MAX_PER_KERNEL,
                 captures=0, replays=0, eager_rare=0, eager_budget=0,
                 eager_repair=0, eager_normal=0, pressure_closed=False)
    old_call = Kernel.__call__
    old_normal = Normal.__call__

    def direct(kernel, args):
        return tuple(value.clone() for value in kernel.function(*args))

    def call(kernel, *args):
        if torch.is_grad_enabled():
            raise RuntimeError('Inference-only contact executor')
        if not all(not torch.is_tensor(arg) or arg.is_cuda for arg in args):
            raise ValueError('CUDA inputs required')
        batch = len(args[0])
        fine = isinstance(args[-1], float) and args[-1] not in (.002, .01)
        if fine or batch not in COMMON_BATCHES:
            stats['eager_rare'] += 1
            return direct(kernel, args)
        key = kernel.signature(args)
        if key in kernel.entries:
            stats['replays'] += 1
            return old_call(kernel, *args)
        if (stats['captures'] >= MAX_GRAPHS
                or len(kernel.entries) >= min(MAX_PER_KERNEL, kernel.max_shapes)
                or stats['pressure_closed']):
            stats['eager_budget'] += 1
            return direct(kernel, args)
        if not headroom_ok(args[0].device):
            stats['pressure_closed'] = True
            stats['eager_budget'] += 1
            return direct(kernel, args)
        # Count admission before capture, including a failed attempt. The
        # limit spans every kernel instance and the reference preflight.
        stats['captures'] += 1
        return old_call(kernel, *args)

    normal_keys = weakref.WeakKeyDictionary()

    def normal_call(handle, velocity, omega, *, gap, normal, lever, boundary,
                    side, dt, upstream_bound=None):
        kwargs = dict(gap=gap, normal=normal, lever=lever, boundary=boundary,
                      side=side, dt=dt)
        if handle.with_history:
            kwargs['upstream_bound'] = upstream_bound
        # The normal projector also keeps per-signature handles outside
        # Kernel.entries. Only admit its common FP32 coarse signatures.
        common = (len(velocity) in COMMON_BATCHES and dt == .002
                  and velocity.dtype == torch.float32 and not torch.is_grad_enabled())
        key = (tuple(gap.shape), velocity.dtype, velocity.device, side, dt)
        seen = normal_keys.setdefault(handle, set())
        if common and key not in seen:
            common = (len(seen) < MAX_PER_KERNEL and stats['captures'] < MAX_GRAPHS
                      and not stats['pressure_closed'] and headroom_ok(velocity.device))
        if not common:
            stats['eager_normal'] += 1
            return handle.reference(velocity, omega, **kwargs)
        result = old_normal(handle, velocity, omega, **kwargs)
        if handle.entries:
            seen.add(key)
        return result

    Kernel.__call__ = call
    Kernel._bounded_v213 = True
    Normal.__call__ = normal_call
    for physics in (policy.model.physics, policy._reference_physics):
        if physics is None:
            continue
        factory = physics._repair_mathematical_core
        def repair_factory(original=factory):
            kernel = original()
            if not isinstance(kernel, Kernel):
                return kernel
            def repair(*args):
                stats['eager_repair'] += 1
                return direct(kernel, args)
            return repair
        physics._repair_mathematical_core = repair_factory
    return stats
