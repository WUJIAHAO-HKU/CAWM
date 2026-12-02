"""Selective W8A8 QAT for learned Linear modules, with explicit conversion status.

Physical state, contact solving and camera geometry remain FP32. Recurrent state
and nonlinear gates stay FP32; selected GRUCell matrix products use W8A8 Q/DQ.
The frozen Q/DQ reference is an accuracy/export artifact, not an INT8 GPU engine.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F
from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver


@dataclass(frozen=True)
class QuantizationSpec:
    prefixes: tuple[str, ...] = ("graph", "imagination", "residual_head", "contact_head", "event_head", "reward_head")
    weight_bits: int = 8
    activation_bits: int = 8
    weight_axis: int = 0
    quant_min: int = -128
    quant_max: int = 127
    arithmetic: str = "fake_quant_float"


class QATLinear(nn.Module):
    def __init__(self, linear: nn.Linear, *, quant_min=-128, quant_max=127):
        super().__init__()
        if (quant_min,quant_max)!=(-128,127):
            raise ValueError("Standard signed INT8 ONNX Q/DQ requires range [-128,127]")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight, self.bias = linear.weight, linear.bias
        self.weight_fake_quant = FakeQuantize(
            observer=MovingAveragePerChannelMinMaxObserver, quant_min=quant_min, quant_max=quant_max,
            dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0,
        )
        self.activation_fake_quant = FakeQuantize(
            observer=MovingAverageMinMaxObserver, quant_min=quant_min, quant_max=quant_max,
            dtype=torch.qint8, qscheme=torch.per_tensor_symmetric,
        )

    def forward(self, value):
        # Explicit FP32 here is deliberate: only the quantization numerics change.
        return F.linear(self.activation_fake_quant(value.float()),
                        self.weight_fake_quant(self.weight.float()), self.bias)


class QATGRUCell(nn.Module):
    """PyTorch GRUCell equations with separately quantizable gate GEMMs."""
    def __init__(self, cell: nn.GRUCell, *, quant_min=-128, quant_max=127):
        super().__init__()
        self.input_size,self.hidden_size=cell.input_size,cell.hidden_size
        input_linear=nn.Linear(cell.input_size,3*cell.hidden_size,bias=cell.bias)
        hidden_linear=nn.Linear(cell.hidden_size,3*cell.hidden_size,bias=cell.bias)
        input_linear.weight=cell.weight_ih;hidden_linear.weight=cell.weight_hh
        if cell.bias:
            input_linear.bias=cell.bias_ih;hidden_linear.bias=cell.bias_hh
        self.input_linear=QATLinear(input_linear,quant_min=quant_min,quant_max=quant_max).to(cell.weight_ih.device)
        self.hidden_linear=QATLinear(hidden_linear,quant_min=quant_min,quant_max=quant_max).to(cell.weight_hh.device)

    def forward(self,value,hidden=None):
        if hidden is None:
            hidden=value.new_zeros(*value.shape[:-1],self.hidden_size)
        ir,iz,inn=self.input_linear(value).chunk(3,-1)
        hr,hz,hn=self.hidden_linear(hidden).chunk(3,-1)
        reset=(ir+hr).sigmoid()
        update=(iz+hz).sigmoid()
        candidate=(inn+reset*hn).tanh()
        return candidate+update*(hidden.float()-candidate)


class FrozenQDQLinear(nn.Module):
    """Int8 weight storage + floating Q/DQ accuracy reference; not integer compute."""
    def __init__(self, qat: QATLinear):
        super().__init__()
        for observer in (qat.weight_fake_quant,qat.activation_fake_quant):
            if bool(observer.observer_enabled.item()):
                raise RuntimeError("Freeze all observers before exporting the Q/DQ reference")
            if not bool(observer.fake_quant_enabled.item()):
                raise RuntimeError("Q/DQ conversion requires fake quantization to be enabled")
            process=observer.activation_post_process
            if not torch.isfinite(process.min_val).all() or not torch.isfinite(process.max_val).all():
                raise RuntimeError("Observers have not seen finite calibration inputs")
        self.quant_min=qat.weight_fake_quant.quant_min
        self.quant_max=qat.weight_fake_quant.quant_max
        if (self.quant_min,self.quant_max)!=(-128,127):
            raise ValueError("Q/DQ conversion requires declared full signed INT8 range")
        scale = qat.weight_fake_quant.scale.detach().float().clamp_min(1e-12)
        if scale.numel() != qat.out_features:
            raise RuntimeError("Weight observers have not seen representative training data")
        self.register_buffer("weight_scale", scale)
        # Reuse the frozen operator's rounding. At normalized extrema 127.5,
        # reciprocal multiplication inside fake-quant and direct division can
        # land on different sides of a float32 half-way tie.
        with torch.no_grad():
            quantized_float=qat.weight_fake_quant(qat.weight.detach().float())
            codes=(quantized_float/scale[:,None]).round().clamp(self.quant_min,self.quant_max).to(torch.int8)
        self.register_buffer("weight_int8",codes)
        self.register_buffer("activation_scale", qat.activation_fake_quant.scale.detach().float().clone())
        self.register_buffer("activation_zero_point", torch.zeros_like(self.activation_scale,dtype=torch.int32))
        self.register_buffer("bias", None if qat.bias is None else qat.bias.detach().float().clone())
        self.in_features, self.out_features = qat.in_features, qat.out_features

    def forward(self, value):
        activation = torch.fake_quantize_per_tensor_affine(value.float(), self.activation_scale, self.activation_zero_point, self.quant_min, self.quant_max)
        weight = self.weight_int8.float() * self.weight_scale[:, None]
        # Keep a weight Q/DQ node in export as well as the activation Q/DQ.
        weight = torch.fake_quantize_per_channel_affine(weight, self.weight_scale,
                    torch.zeros_like(self.weight_scale,dtype=torch.int32), 0, self.quant_min,self.quant_max)
        return F.linear(activation, weight, self.bias)


def prepare_qat(model: nn.Module, spec: QuantizationSpec | None = None, *, inplace=False):
    spec = spec or QuantizationSpec()
    if spec.weight_bits != 8 or spec.activation_bits != 8 or spec.weight_axis != 0:
        raise ValueError("This validated preparation path supports only symmetric W8A8 axis-0 weights")
    if (spec.quant_min,spec.quant_max)!=(-128,127):
        raise ValueError("Exportable signed W8A8 requires quant_min=-128, quant_max=127")
    model = model if inplace else copy.deepcopy(model)
    names = []
    for name, module in list(model.named_modules()):
        if not any(name == p or name.startswith(p + ".") for p in spec.prefixes):
            continue
        if isinstance(module,(nn.Linear,nn.GRUCell)):
            parent_name, _, field = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            if isinstance(module,nn.GRUCell):
                setattr(parent,field,QATGRUCell(module,quant_min=spec.quant_min,quant_max=spec.quant_max))
                names.extend([name+".input_linear",name+".hidden_linear"])
            else:
                setattr(parent, field, QATLinear(module,quant_min=spec.quant_min,quant_max=spec.quant_max).to(module.weight.device))
                names.append(name)
    if not names:
        raise ValueError("No supported Linear modules matched the declared quantization prefixes")
    model._qat_metadata = {**asdict(spec), "quantized_modules": names, "deployment_int8_engine": False}
    return model.train()


def freeze_observers(model: nn.Module):
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            module.disable_observer()


def convert_to_qdq_reference(model: nn.Module):
    converted = copy.deepcopy(model).eval()
    found = False
    for name, module in list(converted.named_modules()):
        if isinstance(module, QATLinear):
            parent_name, _, field = name.rpartition(".")
            parent = converted.get_submodule(parent_name) if parent_name else converted
            setattr(parent, field, FrozenQDQLinear(module))
            found = True
    if not found:
        raise ValueError("Model has no prepared QAT modules")
    converted._qat_metadata = {**getattr(model,"_qat_metadata",{}),
                               "arithmetic":"frozen_qdq_float_reference", "deployment_int8_engine":False}
    return converted
