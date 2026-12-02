"""Fuse small contact QPs while retaining the complete physical recurrence.

This is an inference-only execution adapter. The frozen raw equations, active
sets, 16+24 iterations, physical microsteps and final audits remain unchanged.
Every encountered batch/dt signature is checked against the unfused raw kernel
before it can contribute an action. No neural parameter is added or changed.
"""
import json
import os
import time
import types

import torch


def install(model, event=None, fusion=None):
    import contact_math_kernel as mathematical
    from cuda_graph_kernel import CapturedContactKernel
    import tiny_qp_tensors as qp

    physics = model.physics
    if physics.backend != 'cudagraph':
        raise ValueError('Use the declared CUDAgraph inference backend')
    reference = mathematical.make_contact_kernel(physics.cfg)
    original_factory = physics._mathematical_core
    checked = set()
    fusion=fusion or os.environ.get('QAWM_CONTACT_KERNEL_FUSION','whole')
    if fusion not in ('whole','small_QPs'):raise ValueError('Unknown contact fusion backend')
    stats = dict(backend='compiled-complete-contact-v1', fusion=fusion, calls=0,
                 checked_signatures=[], neural_architecture_changed=False,
                 constraints_removed=False, substeps_changed=False)

    def emit(**record):
        if event:
            event(dict(epoch=time.time(), **record))

    def fused(function, name):
        compiled = torch.compile(function, fullgraph=True, dynamic=False,
                                 backend='inductor', options={'triton.cudagraphs': False})
        return compiled

    if fusion=='whole':
        # The same full kernel is already used by the fixed-B4 AOT training
        # backend. Inference specializes the complete equations for B16/B1,
        # allowing fusion across all original 16+24 recurrence iterations.
        raw=fused(reference,'complete_contact_core')
    else:
        namespace = dict(mathematical.__dict__)
        for name in ('prepare_floor_geometry', 'floor_normal_prepared',
                     'prepare_finger_geometry', 'finger_normal_prepared'):
            namespace[name] = fused(getattr(qp, name), name)
        namespace['implicit_drive'] = fused(namespace['implicit_drive'], 'implicit_drive')
        factory = types.FunctionType(mathematical.make_contact_kernel.__code__, namespace,
                                     'make_fused_contact_kernel')
        raw = factory(physics.cfg)
    captured = CapturedContactKernel(raw)

    def kernel(*args):
        if torch.is_grad_enabled():
            return original_factory()(*args)
        signature = CapturedContactKernel.signature(args)
        if signature not in checked:
            emit(phase='first_actual_signature_reference', batch=len(args[0]), dt=args[-1])
            expected = reference(*args)
            torch.cuda.synchronize(args[0].device)
            emit(phase='fused_QP_compile_and_capture', batch=len(args[0]), dt=args[-1])
            observed = captured(*args)
            torch.cuda.synchronize(args[0].device)
            floats = [(left, right) for left, right in zip(expected, observed) if left.is_floating_point()]
            flags = all(torch.equal(left, right) for left, right in zip(expected, observed)
                        if left.dtype == torch.bool)
            finite = all(torch.isfinite(right).all().item() for _, right in floats)
            close = all(torch.allclose(left, right, rtol=2e-5, atol=1e-10) for left, right in floats)
            maximum_error = max(float((left-right).abs().max()) for left, right in floats)
            receipt = dict(batch=len(args[0]), dt=args[-1], forward_allclose=close,
                           validity_identical=flags, finite=finite, maximum_absolute_error=maximum_error)
            stats['checked_signatures'].append(receipt)
            emit(phase='actual_signature_comparison', **receipt)
            if not (flags and finite and close):
                raise RuntimeError('Fused physical equations failed actual reference comparison: '+json.dumps(receipt))
            checked.add(signature)
        else:
            observed = captured(*args)
        stats['calls'] += 1
        if stats['calls'] % 200 == 0:
            emit(phase='physical_controls_progress', kernel_calls=stats['calls'])
        return observed

    physics._mathematical_core = lambda: kernel
    from exact_repair_exit import install as install_repair_exit
    stats['repair_identity_exit']=install_repair_exit(physics)
    return stats
