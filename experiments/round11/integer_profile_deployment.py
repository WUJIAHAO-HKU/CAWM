"""Frozen W8A8 GEMMs for the declared QAT rollout profiles.

Observation and physics stay in their original precision. The deployed graph
therefore retains the FP32 master tensors as well as the INT8 rollout cache;
report this actual residency rather than a nominal fourfold memory reduction.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from profiles import ProfileLinear


class IntegerProfileLinear(ProfileLinear):
    def forward(self,x):
        state=self.profile_state
        if state.phase!='imagination' or state.profile=='FP32':
            return F.linear(x.float(),self.weight.float(),None if self.bias is None else self.bias.float())
        if self.training or torch.is_grad_enabled():
            raise RuntimeError('Frozen integer deployment requires eval and inference/no_grad mode')
        if state.profile=='FP16':
            return F.linear(x.half(),self._deploy_half_weight,self._deploy_half_bias).float()
        if state.profile!='W8A8':raise ValueError('Unknown deployment profile')
        if self.weight._version!=self._deploy_weight_version:
            raise RuntimeError('Master weights changed after integer packing')
        shape=x.shape[:-1];rows=math.prod(shape);columns=self.in_features
        flat=x.reshape(rows,columns).float()
        # Match the frozen fake-quant kernel's reciprocal multiplication.
        # Division can round opposite ways at a half-integer boundary.
        quantized=torch.round(flat*self._deploy_activation_scale.reciprocal()).clamp(-128,127).to(torch.int8)
        # The deployed CUDA INT8 kernel requires at least16 rows. Pad small
        # candidate/mean batches to32 so B1/B4/B16 use the same valid layout.
        padded_rows=((rows+31)//32)*32
        padded=F.pad(quantized,(0,self._deploy_padded_in-columns,0,padded_rows-rows))
        accum=torch._int_mm(padded.contiguous(),self._deploy_int8_weight_T)
        result=accum[:rows,:self.out_features].float()*self._deploy_activation_scale*self._deploy_weight_scales
        if self.bias is not None:result=result+self.bias.float()
        self._deploy_calls+=1
        self._deploy_last_device=str(x.device)
        return result.reshape(*shape,self.out_features)


def install_integer_profiles(model):
    if model.training or not hasattr(model,'_precision_state'):
        raise ValueError('Only a frozen, prepared QAT model is accepted')
    records=[]
    for name,module in list(model.named_modules()):
        if not isinstance(module,ProfileLinear):continue
        if type(module) is not ProfileLinear:raise ValueError('Unknown or already deployed linear semantics:'+name)
        for quantizer in [module.weight_fake_quant,module.activation_fake_quant]:
            if bool(quantizer.observer_enabled.item()):raise ValueError('Observers must be frozen:'+name)
            if not bool(quantizer.fake_quant_enabled.item()):raise ValueError('QAT rounding/clip definition not enabled:'+name)
            if quantizer.quant_min!=-128 or quantizer.quant_max!=127:raise ValueError('Unexpected integer range')
            if bool((quantizer.zero_point!=0).any()):raise ValueError('Signed symmetric zero-point0 required')
            if not bool(torch.isfinite(quantizer.scale).all() and (quantizer.scale>0).all()):raise ValueError('Invalid frozen quantization scale')
        scales=module.weight_fake_quant.scale.detach().float()
        if scales.numel()!=module.out_features or module.activation_fake_quant.scale.numel()!=1:
            raise ValueError('Per-output-channel W8 / per-tensor A8 required')
        # One-time packing uses the actual frozen QAT quantizer, including its
        # device-specific tie behavior. Deployment does not quantize weights
        # again on every small GEMM.
        with torch.no_grad():
            rounded_weight=module.weight_fake_quant(module.weight.detach().float())
        quantized=torch.round(rounded_weight/scales[:,None]).clamp(-128,127).to(torch.int8)
        padded_in=((module.in_features+31)//32)*32;padded_out=((module.out_features+31)//32)*32
        packed=F.pad(quantized,(0,padded_in-module.in_features,0,padded_out-module.out_features)).T.contiguous()
        module.register_buffer('_deploy_int8_weight_T',packed)
        module.register_buffer('_deploy_activation_scale',module.activation_fake_quant.scale.detach().float().clone())
        module.register_buffer('_deploy_weight_scales',scales.clone())
        module.register_buffer('_deploy_half_weight',module.weight.detach().half())
        module.register_buffer('_deploy_half_bias',None if module.bias is None else module.bias.detach().half())
        module._deploy_padded_in=padded_in;module._deploy_calls=0
        module._deploy_last_device=None;module._deploy_weight_version=module.weight._version
        module.__class__=IntegerProfileLinear
        records.append(dict(name=name,in_features=module.in_features,out_features=module.out_features,
            packed_INT8_bytes=packed.numel(),activation_padding='M/K/N multiple32'))
    if not records:raise ValueError('No declared QAT rollout linear operators')
    model._integer_deployment_receipt=dict(schema='qawm-frozen-W8A8-int-mm-v1',operators=records,
        real_INT8_GEMM='torch._int_mm with INT32 accumulation',
        dequantization='FP32 per-output-channel scales and bias; GRU gates and physics unchanged',
        observation='original FP32 master operators retained',
        residency='FP32 masters+FP16 cache+paddedINT8 cache+quantizer buffers; measure peak memory directly',
        GPU_validated=False,latency_validated=False,task_result=None)
    return model._integer_deployment_receipt


def integer_execution_receipt(model):
    calls=[]
    for name,module in model.named_modules():
        if isinstance(module,IntegerProfileLinear):
            calls.append(dict(name=name,calls=module._deploy_calls,last_device=module._deploy_last_device))
    return dict(operators=calls,total_calls=sum(x['calls'] for x in calls),
        actual_GPU_calls=sum(x['calls'] for x in calls if x['last_device'] and x['last_device'].startswith('cuda:')),
        no_latency_or_task_claim_from_operator_checks=True)
