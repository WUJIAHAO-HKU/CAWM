"""Frozen QAT checkpoint export. Neural GEMMs switch; physical arithmetic does not."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import hashlib
import json
import types
import torch
from torch.nn import functional as F
from profiles import (ProfileLinear, prepare_switchable, calibration_mode,
                      scale_report, precision_phase, set_precision_profile)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class QATExecutor:
    def __init__(self, model):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Export requires frozen eval-mode weights')
        self.model = model
        self.calls = {'FP16': 0, 'W8A8': 0}
        self.layers = {}
        self.integer_enabled = True
        scale_report(model)
        for name, layer in model.named_modules():
            if isinstance(layer, ProfileLinear):
                self._bind(name, layer)
        if not self.layers:
            raise ValueError('No QAT operators')

    def _bind(self, name, layer):
        wf, af = layer.weight_fake_quant, layer.activation_fake_quant
        if bool(wf.observer_enabled.item()) or bool(af.observer_enabled.item()):
            raise ValueError('Cannot export changing calibration')
        if af.scale.numel() != 1 or bool(wf.zero_point.any()) or bool(af.zero_point.any()):
            raise ValueError('Expected trained symmetric per-tensor A8 / per-channel W8')
        if not bool((wf.scale > 0).all() & (af.scale > 0).all()):
            raise ValueError('Invalid trained scale')
        weight = layer.weight.detach()
        n, k = weight.shape
        # Division by scales must match PyTorch FakeQuantize, including ties.
        qw = torch.round(weight * wf.scale.reciprocal()[:, None]).clamp(wf.quant_min, wf.quant_max).to(torch.int8)
        packed = F.pad(qw, (0, (-k) % 32, 0, (-n) % 8)).t().contiguous()
        w16 = weight.half()
        b16 = None if layer.bias is None else layer.bias.detach().half()
        native = layer.forward

        def forward(x):
            state = layer.profile_state
            if state.phase != 'imagination' or state.profile == 'FP32':
                return native(x)
            self.calls[state.profile] += 1
            if state.profile == 'FP16':
                return F.linear(x.half(), w16, b16).float()
            if not self.integer_enabled:
                return native(x)
            if x.device.type != 'cuda':
                raise ValueError('Actual INT8 export requires CUDA')
            flat = x.reshape(-1, k).float()
            if flat.numel() == 0:
                return native(x)
            m = len(flat)
            qx = torch.round(flat * af.scale.reciprocal()).clamp(af.quant_min, af.quant_max).to(torch.int8)
            qx = F.pad(qx, (0, (-k) % 32, 0, (-m) % 32)).contiguous()
            result = torch._int_mm(qx, packed)[:m, :n].float()
            result = result * (af.scale * wf.scale[None, :])
            if layer.bias is not None:
                result = result + layer.bias
            result = result.masked_fill(~flat.isfinite().all(-1, keepdim=True), float('nan'))
            return result.reshape(*x.shape[:-1], n)

        layer.forward = forward
        self.layers[name] = dict(layer=layer, fake_forward=native)

    def select(self, model, profile):
        if model is not self.model:
            raise ValueError('Executor bound to another model')
        set_precision_profile(model, profile)

    @contextmanager
    def profile(self, name):
        old = self.model._precision_state.profile
        self.select(self.model, name)
        try:
            yield
        finally:
            self.select(self.model, old)


def load_qat(policy, checkpoint, binding_file):
    """Explicit development migration: preserves runtime, replaces ALL master weights."""
    binding = json.loads(Path(binding_file).read_text())
    if sha(checkpoint) != binding['checkpoint_sha256']:
        raise ValueError('QAT checkpoint hash mismatch')
    if sha(Path(__file__).with_name('profiles.py')) != binding['profiles_source_sha256']:
        raise ValueError('QAT profile implementation differs from training')
    model = policy.model
    payload = torch.load(checkpoint, map_location=next(model.parameters()).device, weights_only=False)
    count = int(payload['actual_qat_optimizer_updates'])
    if count != binding['actual_updates'] or count != int(payload['state_dict']['qat_optimizer_steps']):
        raise ValueError('QAT update ledger differs')
    if payload['profile_updates'] != binding['profile_updates']:
        raise ValueError('QAT per-profile ledger differs')
    if payload['teacher_checkpoint_sha256'] != binding['teacher']:
        raise ValueError('Different QAT teacher')
    from dataclasses import asdict
    if asdict(model.cfg) != payload['config']:
        raise ValueError('QAT architecture/config differs from current runtime')
    # Inference wrappers assigned to the instance survive prepare_switchable's
    # class mixin. Give those outermost entry points explicit phase boundaries.
    prior_observe, prior_imagine = model.observe, model.imagine
    prepare_switchable(model)
    model.load_state_dict(payload['state_dict'], strict=True)
    model.eval().requires_grad_(False)
    calibration_mode(model, False)
    for field, method, phase in [('observe', prior_observe, 'observation'),
                                  ('imagine', prior_imagine, 'imagination')]:
        def wrap(fn, which):
            @wraps(fn)
            def call(*args, **kwargs):
                with precision_phase(model, which):
                    return fn(*args, **kwargs)
            return call
        setattr(model, field, wrap(method, phase))
    # A context-only cache built for FP32 can return stale values after a switch.
    # Keep the full residual head, evaluating its current precision each time.
    if hasattr(model, '_evaluate_constant_control_residual_head'):
        def residual(self, context, action):
            return self.residual_head(torch.cat((context, action), -1).float())
        model._evaluate_constant_control_residual_head = types.MethodType(residual, model)
        policy._static_residual_cache.update(enabled=False, reason='QAT phase-safe recomputation')
    executor = QATExecutor(model)
    if list(executor.layers) != payload['quantization_metadata']['quantized_operators']:
        raise ValueError('Quantized operator inventory differs from trained checkpoint')
    policy.planner.profile_setter = executor.select
    receipt = dict(schema='qawm-qat-export-v215', checkpoint_sha256=sha(checkpoint),
                   teacher_sha256=binding['teacher'], actual_updates=count,
                   profile_updates=payload['profile_updates'],
                   training_complete=binding['training_complete'],
                   quantized_operators=list(executor.layers),
                   source_sha256=sha(__file__),
                   deployment_runtime='v213 physical executor; explicit development migration',
                   formal_results_eligible=False,
                   observation='FP32', physical_state='FP32; inherited internal solver arithmetic',
                   activation_scale='frozen QAT per tensor', weight_scale='frozen QAT per output channel')
    policy.qat_export_receipt = receipt
    return executor, receipt
