"""Inference-only shared-weight precision and MPPI search allocation."""
from dataclasses import asdict,replace
from pathlib import Path
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from transport_horizon_allocator_v140 import HorizonSettings,choose

# Restrict deployment quantization to the visual contact graph's Linear layers
# and prediction heads. Both GRUs and contact impulse arithmetic keep FP32.
ROOTS={'graph','event_head','contact_head','reward_head','uncertainty_head','measurement_visibility_head'}

def quant_rows(x):
    scale=x.abs().amax(dim=1,keepdim=True).clamp_min(1e-30)/127.
    return (x/scale).round().clamp(-127,127).to(torch.int8),scale

class RolloutPrecision:
    def __init__(self,model):
        if model.training or hasattr(model,'_precision_state'):
            raise ValueError('Requires the frozen eval-mode FP32 model for dynamic PTQ.')
        self.profile='FP32'
        self.counts={'FP16':0,'W8A8':0}
        self.layers=[]
        for name,layer in model.named_modules():
            if name.split('.')[0] in ROOTS and type(layer) is nn.Linear:
                self.bind(layer)
                self.layers.append(name)
        if not self.layers:
            raise ValueError('No eligible rollout linear layers in checkpoint')

    @torch.no_grad()
    def bind(self,layer):
        if layer.weight.dtype!=torch.float32 or layer.weight.device.type!='cuda':
            raise ValueError('CUDA and FP32 master weights required')
        native=layer.forward
        half=layer.weight.half()
        half_bias=layer.bias.half() if layer.bias is not None else None
        qw,scale=quant_rows(layer.weight)
        rows,cols=qw.shape
        padcols=(-cols)%32
        qw=F.pad(qw,(0,padcols,0,(-rows)%8)).contiguous().t()
        def mixed(x):
            if self.profile=='FP32':
                return native(x)
            self.counts[self.profile]+=1
            if self.profile=='FP16':
                return F.linear(x.half(),half,half_bias).float()
            flat=x.reshape(-1,cols).float()
            if not flat.numel():return native(x)
            qx,sx=quant_rows(flat)
            m=len(flat)
            # cuBLAS int8 tensor-core GEMM needs aligned tiles even for the
            # single-sequence MPPI mean check. Padding cannot alter valid dots.
            qx=F.pad(qx,(0,padcols,0,(-m)%32)).contiguous()
            y=torch._int_mm(qx,qw)[:m,:rows].float()*sx*scale.t()
            if layer.bias is not None:y=y+layer.bias
            y=y.masked_fill(~flat.isfinite().all(dim=1,keepdim=True),float('nan'))
            return y.reshape(*x.shape[:-1],rows)
        layer.forward=mixed

    def select(self,model,profile):
        if profile not in ('FP32','FP16','W8A8'):
            raise ValueError('Unsupported precision '+str(profile))
        self.profile=profile

def install(policy,settings=HorizonSettings()):
    planner=policy.planner
    if planner.profile_setter is not None or hasattr(planner,'_joint_allocator'):
        raise ValueError('Already configured precision executor')
    executor=RolloutPrecision(policy.model)
    planner._joint_allocator=executor
    planner.profile_setter=executor.select
    original=planner.plan
    receipt=dict(schema='qawm-online-joint-budget-v214',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 learned_or_PPO_allocator=False,precision_layers=executor.layers,
                 quantization='dynamic activation per row, symmetric PTQ weights per output, CUDA INT8 GEMM -> INT32',
                 settings=asdict(settings))
    def plan(belief,*,budget=None,generator=None):
        nominal=(budget or planner.budget).validate()
        if nominal.candidates!=16 or nominal.iterations!=1:
            raise ValueError('Unregistered nominal search budget')
        gaps,_geometry,_normals=policy.model.physics.gaps_and_normals(belief.physical)
        xy=(belief.physical.object_position_m[:,:2]-belief.goal_position_m[:,:2]).norm(dim=-1)
        h=choose(gaps,xy,settings)
        cautious=not bool(torch.isfinite(gaps).all() & torch.isfinite(xy).all()) or bool(xy[0]<=settings.minimum_target_distance_m)
        profile='W8A8' if h==settings.transport_horizon else ('FP32' if cautious else 'FP16')
        selected=replace(nominal,horizon=h,candidates=8 if profile=='W8A8' else 16,profile=profile).validate()
        evidence=dict(receipt,selected_horizon=h,nominal_budget=asdict(nominal),selected_budget=asdict(selected))
        before=executor.counts.copy()
        def audit():
            evidence['low_precision_linear_calls']={k:v-before[k] for k,v in executor.counts.items()}
            return evidence
        previous=executor.profile
        try:
            executor.select(policy.model,profile)
            action,record=original(belief,budget=selected,generator=generator)
            record['budget_allocation']=audit()
            if record['budget']!=asdict(selected) or (profile!='FP32' and not evidence['low_precision_linear_calls'][profile]):
                raise RuntimeError('Selected budget was not executed')
            return action,record
        except Exception as error:
            if isinstance(getattr(error,'record',None),dict):
                error.record['budget_allocation']=audit()
            raise
        finally:executor.select(policy.model,previous)
    planner.plan=plan
    return receipt

