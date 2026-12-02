"""Shared-master neural-rollout profiles; observation/physics remain FP32."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib,json
import torch
from torch import nn
from torch.nn import functional as F
from torch.ao.quantization import FakeQuantize,MovingAverageMinMaxObserver,MovingAveragePerChannelMinMaxObserver

ROLLOUT_PREFIXES=('graph','imagination','node_prior','edge_prior','event_head','contact_head',
    'reward_head','uncertainty_head','measurement_visibility_head','residual_head','residual_load_adapter')
PROFILES=('FP16','W8A8')

@dataclass
class ProfileState:
    profile:str='FP32'
    phase:str='observation'
    calibrating:bool=False

class ProfileLinear(nn.Module):
    def __init__(self,linear,state):
        super().__init__();self.in_features=linear.in_features;self.out_features=linear.out_features
        self.weight=linear.weight;self.bias=linear.bias;self.profile_state=state
        self.weight_fake_quant=FakeQuantize(observer=MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,quant_max=127,dtype=torch.qint8,qscheme=torch.per_channel_symmetric,ch_axis=0)
        self.activation_fake_quant=FakeQuantize(observer=MovingAverageMinMaxObserver,
            quant_min=-128,quant_max=127,dtype=torch.qint8,qscheme=torch.per_tensor_symmetric)
        self.to(linear.weight.device)
    def forward(self,x):
        s=self.profile_state
        if s.phase!='imagination' or s.profile=='FP32':return F.linear(x.float(),self.weight.float(),None if self.bias is None else self.bias.float())
        if s.profile=='FP16':return F.linear(x.half(),self.weight.half(),None if self.bias is None else self.bias.half()).float()
        if s.profile!='W8A8':raise ValueError('Unknown neural profile:'+s.profile)
        return F.linear(self.activation_fake_quant(x.float()),self.weight_fake_quant(self.weight.float()),None if self.bias is None else self.bias.float())

class ProfileGRUCell(nn.Module):
    def __init__(self,cell,state):
        super().__init__();self.input_size=cell.input_size;self.hidden_size=cell.hidden_size;self.profile_state=state
        a=nn.Linear(cell.input_size,3*cell.hidden_size,bias=cell.bias);b=nn.Linear(cell.hidden_size,3*cell.hidden_size,bias=cell.bias)
        a.weight=cell.weight_ih;b.weight=cell.weight_hh
        if cell.bias:a.bias=cell.bias_ih;b.bias=cell.bias_hh
        self.input_linear=ProfileLinear(a,state);self.hidden_linear=ProfileLinear(b,state)
    def forward(self,x,h=None):
        if h is None:h=x.new_zeros(*x.shape[:-1],self.hidden_size)
        s=self.profile_state
        if s.phase!='imagination' or s.profile=='FP32':
            return torch._VF.gru_cell(x.float(),h.float(),self.input_linear.weight,self.hidden_linear.weight,self.input_linear.bias,self.hidden_linear.bias)
        ir,iz,inn=self.input_linear(x).chunk(3,-1);hr,hz,hn=self.hidden_linear(h).chunk(3,-1)
        reset=(ir+hr).sigmoid();update=(iz+hz).sigmoid();candidate=(inn+reset*hn).tanh()
        return candidate+update*(h.float()-candidate)

@contextmanager
def precision_phase(model,phase):
    old=model._precision_state.phase;model._precision_state.phase=phase
    try:yield
    finally:model._precision_state.phase=old

class ProfiledModelMixin:
    def observe(self,*args,**kwargs):
        depth=getattr(self,'_qat_observation_depth',0)
        self._qat_observation_depth=depth+1
        try:
            with precision_phase(self,'observation'):return super().observe(*args,**kwargs)
        finally:self._qat_observation_depth=depth
    def imagine(self,*args,**kwargs):
        with precision_phase(self,'imagination'):
            result=super().imagine(*args,**kwargs)
        # Observed-history/future-posterior updates can invoke a nested H1
        # process prior. It must not replace the H1/H5/H10 task rollout used
        # by contact distillation after the full objective returns.
        if not getattr(self,'_qat_observation_depth',0):
            self._qat_last_prediction=result;self._qat_last_belief=args[0];self._qat_last_actions=args[1]
        return result
    def forward(self,*args,**kwargs):return self.imagine(*args,**kwargs)

def prepare_switchable(model,*,variant_id='M0'):
    if variant_id!='M0' or getattr(model,'variant_id','M0')!='M0':raise ValueError('This formal QAT release supports complete M0 only; ablation semantics require a separate explicit adapter')
    if hasattr(model,'_precision_state'):raise ValueError('Model already prepared')
    if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Shared master parameters must be FP32')
    for name,module in model.named_modules():
        if any(name==p or name.startswith(p+'.') for p in ROLLOUT_PREFIXES) and isinstance(module,nn.GRUCell) and type(module) is not nn.GRUCell:
            raise ValueError('Custom recurrent semantics cannot be replaced by ordinary GRU:'+name)
    state=ProfileState();names=[];parents=[]
    for name,module in list(model.named_modules()):
        if not any(name==p or name.startswith(p+'.') for p in ROLLOUT_PREFIXES):continue
        if not isinstance(module,(nn.Linear,nn.GRUCell)):continue
        parent,_,field=name.rpartition('.');owner=model.get_submodule(parent) if parent else model
        if isinstance(module,nn.Linear):new=ProfileLinear(module,state);names.append(name)
        else:new=ProfileGRUCell(module,state);names.extend((name+'.input_linear',name+'.hidden_linear'))
        setattr(owner,field,new);parents.append(name)
    if not names:raise ValueError('No full-rollout operators matched')
    missing=[p for p in ROLLOUT_PREFIXES if not any(n==p or n.startswith(p+'.') for n in parents)]
    if missing:raise ValueError('Required imagined module absent:'+','.join(missing))
    model._precision_state=state;model.__class__=type('Switchable'+type(model).__name__,(ProfiledModelMixin,type(model)),{})
    model.register_buffer('qat_optimizer_steps',torch.zeros((),dtype=torch.long,device=next(model.parameters()).device))
    model._qat_metadata=dict(schema='full-task-switchable-master-v1',prefixes=list(ROLLOUT_PREFIXES),quantized_operators=names,
        profiles=list(PROFILES),master_parameters='shared FP32',observation_precision='FP32',physical_state_and_score_precision='FP32',
        non_neural_arithmetic='Unchanged bound runtime, including its existing internalFP64 tiny-QP arithmetic',
        neural_operator_scope='All imagined Linear/GRU GEMMs including graph/prior/load-conditioned residual/events/reward/uncertainty; GRU gates and other nonlinear operations FP32',
        weight_format='signed W8 per-output-channel axis0',activation_format='signed A8 per-tensor',quant_min=-128,quant_max=127,
        true_integer_deployment=False,weight_activation_observers='train-only calibration then frozen for all matched recipes')
    return model

def set_precision_profile(model,profile):
    if profile not in ('FP32',)+PROFILES:raise ValueError('Unsupported profile')
    model._precision_state.profile=profile

def calibration_mode(model,enabled):
    model._precision_state.calibrating=bool(enabled)
    for module in model.modules():
        if isinstance(module,FakeQuantize):
            module.enable_observer(enabled);module.enable_fake_quant(not enabled)

def scale_report(model,require_calibrated=True):
    rows={}
    for name,module in model.named_modules():
        if not isinstance(module,ProfileLinear):continue
        row={}
        for kind,fq in [('weight',module.weight_fake_quant),('activation',module.activation_fake_quant)]:
            observer=fq.activation_post_process
            valid=bool(torch.isfinite(observer.min_val).all() and torch.isfinite(observer.max_val).all() and observer.min_val.numel()>0)
            if require_calibrated and not valid:raise ValueError('Uncalibrated operator:'+name+'.'+kind)
            row[kind]=dict(calibrated=valid,scale=fq.scale.detach().cpu().tolist(),zero_point=fq.zero_point.detach().cpu().tolist(),
                min=observer.min_val.detach().cpu().tolist(),max=observer.max_val.detach().cpu().tolist(),quant_min=fq.quant_min,quant_max=fq.quant_max,
                observer_enabled=bool(fq.observer_enabled.item()),fake_quant_enabled=bool(fq.fake_quant_enabled.item()))
        rows[name]=row
    return rows

def tensor_digest(values):
    h=hashlib.sha256()
    for name,v in sorted(values.items()):
        x=v.detach().cpu().contiguous();h.update(name.encode());h.update(str(x.dtype).encode());h.update(str(tuple(x.shape)).encode());h.update(x.numpy().tobytes())
    return h.hexdigest()

def master_digest(model):return tensor_digest(dict(model.named_parameters()))

def clear_captured_rollout(model):
    for name in ('_qat_last_prediction','_qat_last_belief','_qat_last_actions'):
        if hasattr(model,name):setattr(model,name,None)
