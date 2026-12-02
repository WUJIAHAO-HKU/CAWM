"""Retrained architectural ablations with explicit one-factor changes.

These constructors never import data, fit geometry, or borrow a checkpoint.
Every variant first initializes the same complete model under the caller's
seed, so unchanged modules have identical initialization. The helper hash is
bound into formal training/checkpoint metadata.
"""
from dataclasses import replace
import torch
from torch import nn
from full_model import FullVisualQAWMContact

VARIANTS = {
    'M0': dict(change='none', interpretation='full neural visual contact-graph model'),
    'A1': dict(change='no learned observed-history carry',
               interpretation='common geometric/velocity tracking remains; not single-frame sensing'),
    'A2': dict(change='pooled relation MLP replaces message passing',
               interpretation='same visual/geometric inputs and node/edge output dimensions'),
    'A3': dict(change='learned residual removed',
               interpretation='learned visual contact belief and complete physical solver remain'),
}

class NoCarryGRU(nn.GRUCell):
    def __init__(self, original, *, zero_input_prefix=0):
        super().__init__(original.input_size, original.hidden_size, bias=original.bias)
        self.load_state_dict(original.state_dict())
        self.zero_input_prefix=zero_input_prefix
    def forward(self, x, hx=None):
        if self.zero_input_prefix:
            x=torch.cat((torch.zeros_like(x[...,:self.zero_input_prefix]),x[...,self.zero_input_prefix:]),-1)
        zeros=x.new_zeros(*x.shape[:-1],self.hidden_size)
        return super().forward(x, zeros)

class PooledRelationMLP(nn.Module):
    """One pooled context; no neighbor message-passing iteration."""
    def __init__(self):
        super().__init__()
        self.node_input=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64))
        self.edge_input=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32))
        self.context=nn.Sequential(nn.Linear(64+32+128,96),nn.SiLU(),nn.Linear(96,64))
        self.node_output=nn.Sequential(nn.Linear(64+64+64+128,96),nn.SiLU(),nn.Linear(96,64))
        self.edge_output=nn.Sequential(nn.Linear(32+32+64*2+64+128,96),nn.SiLU(),nn.Linear(96,32))
    def forward(self,node_raw,edge_raw,node_visual,edge_visual,hidden):
        n=self.node_input(node_raw);e=self.edge_input(edge_raw)
        g=self.context(torch.cat((n.mean(1),e.mean(1),hidden),-1))
        hn=hidden[:,None].expand(-1,4,-1);he=hidden[:,None].expand(-1,3,-1)
        nodes=self.node_output(torch.cat((n,node_visual,g[:,None].expand(-1,4,-1),hn),-1))
        edges=self.edge_output(torch.cat((e,edge_visual,n[:,:1].expand(-1,3,-1),n[:,1:],
            g[:,None].expand(-1,3,-1),he),-1))
        return nodes,edges

class NoHistoryModel(FullVisualQAWMContact):
    def observe(self, observation, previous=None, **kwargs):
        # Preserve allowed common tracking and prior physical estimates, but
        # no learned recurrent visual hidden state crosses real observations.
        if previous is not None:previous=replace(previous,hidden=torch.zeros_like(previous.hidden))
        return super().observe(observation,previous,**kwargs)

class NoResidualModel(FullVisualQAWMContact):
    def imagine(self,belief,actions,mode='hybrid',**kwargs):
        if mode not in ('hybrid','residual_off'):
            raise ValueError('A3 retains learned contacts; it is not physics_only')
        return super().imagine(belief,actions,mode='residual_off',**kwargs)
    forward=imagine


def build_variant(cfg,variant_id):
    if variant_id not in VARIANTS:raise ValueError('Unimplemented ablation: '+str(variant_id))
    # Complete construction FIRST preserves common initial parameters.
    model=FullVisualQAWMContact(cfg)
    common_rng=torch.get_rng_state()
    if variant_id=='A1':
        model.__class__=NoHistoryModel
        model.posterior=NoCarryGRU(model.posterior)
        model.imagination=NoCarryGRU(model.imagination,zero_input_prefix=128)
    elif variant_id=='A2':model.graph=PooledRelationMLP()
    elif variant_id=='A3':
        model.__class__=NoResidualModel
        del model.residual_head
        del model.residual_load_adapter
    torch.set_rng_state(common_rng)
    model.variant_id=variant_id
    model.ablation_definition=VARIANTS[variant_id].copy()
    return model


def restore_variant(payload,*,runtime_path,runtime_sha256,device='cpu',backend='tensor'):
    import hashlib,json,sys
    from pathlib import Path
    from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
    from full_model import ARCHITECTURE
    if payload.get('architecture')!=ARCHITECTURE:raise ValueError('Wrong architecture')
    protocol=payload['training_protocol'];variant=protocol.get('variant_id')
    if variant not in VARIANTS:raise ValueError('Missing explicit variant identity')
    own_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if protocol.get('variant_helper_sha256')!=own_sha:raise ValueError('Ablation helper source differs')
    root=Path(runtime_path).resolve()
    if hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest()!=runtime_sha256:
        raise ValueError('Runtime source differs')
    if protocol['runtime_manifest_sha256']!=runtime_sha256:raise ValueError('Checkpoint physical runtime differs')
    model=build_variant(NativeCubeModelConfig(**payload['config']),variant)
    model.load_state_dict(payload['state_dict'],strict=True);model=model.to(device)
    sys.path.insert(0,str(root))
    from integrated_entry import prepare_integrated_model
    prepare_integrated_model(model,backend=backend,compile_geometry=False,strict=False,observer_source=None)
    return model
