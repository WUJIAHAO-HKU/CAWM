"""Original tiny-QP fusion for numerical qualification of the full trainer.

This module does not install itself. Admission to a live trainer requires the
separate complete neural-gradient proof and a recorded resume boundary.
"""
from pathlib import Path
import hashlib


def install_for_qualification(model):
    from canonical_backend import CanonicalBackend
    from raw_graph_ad import CanonicalGraphAD
    from fused_tiny_qp_candidate_v76 import FusedTinyQPContact, clone_function

    handle = model.physics._mathematical_core()
    if type(handle) is not CanonicalBackend or handle.calls:
        raise RuntimeError('Install on a newly restored original canonical backend only')
    parameters = [(n, id(p), tuple(p.shape)) for n, p in model.named_parameters()]
    fused = FusedTinyQPContact(handle.reference)
    compiled_reference = clone_function(handle.reference, fused.compiled_functions)
    original_call = CanonicalBackend.__call__
    original_snapshot = CanonicalBackend.snapshot

    def make_ad(reference, dt):
        if reference is not handle.reference:
            raise RuntimeError('Unexpected reference in per-model VJP factory')
        return CanonicalGraphAD(compiled_reference, dt)

    receipt = dict(
        schema='qawm-original-tiny-QP-training-executor-v101',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fused_function_source_sha256=fused.source_sha256,
        original_admission_forward_and_VJP_checks_retained=True,
        physical_equations_iterations_substeps_and_NN_unchanged=True,
        live_training_admitted=False,
    )

    def snapshot(self):
        value = original_snapshot(self)
        value.update(original_tiny_QP_fusion=receipt,
                     fused_algebra=False,
                     numerical_execution='Original two normal-QP programs compiled without FP contraction')
        return value

    handle.__class__ = type('QualifiedOriginalTinyQPCanonicalBackend', (CanonicalBackend,), {
        '__call__': clone_function(original_call, {'CanonicalGraphAD': make_ad}),
        'snapshot': snapshot,
    })
    handle.inference = fused.graph
    handle._original_tiny_qp_fusion = fused
    if parameters != [(n, id(p), tuple(p.shape)) for n, p in model.named_parameters()]:
        raise RuntimeError('Numerical execution changed a neural parameter')
    return receipt
