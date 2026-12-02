"""Mini embodiment/data adapter; original ACT implementation stays pristine."""
import json, random
from pathlib import Path
import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from mini_data import select_state,validate_file
from detr.main import get_args_parser
from detr.models import build_ACT_model
from policy import ACTPolicy

class MiniACTPolicy(ACTPolicy):
    def __init__(self, config):
        nn.Module.__init__(self)
        args = get_args_parser().parse_args(['--ckpt_dir','unused','--policy_class','ACT','--task_name','Mini',
                                             '--seed','1','--num_epochs','1'])
        for k,v in config.items(): setattr(args,k,v)
        self.model = build_ACT_model(args)
        # Native14D state projections retained; action projections match the six Mini commands.
        d = args.hidden_dim
        assert self.model.input_proj_robot_state.in_features == 14
        assert self.model.encoder_joint_proj.in_features == 14
        self.model.encoder_action_proj = nn.Linear(6,d)
        self.model.action_head = nn.Linear(d,6)
        self.model.cuda()
        self.kl_weight = args.kl_weight
        groups = [dict(params=[p for n,p in self.model.named_parameters() if 'backbone' not in n and p.requires_grad]),
                  dict(params=[p for n,p in self.model.named_parameters() if 'backbone' in n and p.requires_grad],lr=args.lr_backbone)]
        self.optimizer = torch.optim.AdamW(groups,lr=args.lr,weight_decay=args.weight_decay)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

class Episodes(Dataset):
    def __init__(self, protocol, stats, split, fixed=False):
        self.root=Path(protocol['data']);self.names=protocol['splits'][split];self.fixed=fixed
        self.qmean=np.array(stats['qpos_mean'],np.float32);self.qstd=np.array(stats['qpos_std'],np.float32)
        self.amean=np.array(stats['action_mean'],np.float32);self.astd=np.array(stats['action_std'],np.float32)
        self.chunk=protocol['policy']['num_queries']
        rng=np.random.RandomState(77)
        self.fixed_samples=[(int(rng.randint(len(self.names))),int(rng.randint(100)))
                            for _ in range(protocol['validation_examples'])]
    def __len__(self): return len(self.fixed_samples) if self.fixed else len(self.names)
    def __getitem__(self,index):
        e,t=self.fixed_samples[index] if self.fixed else (index,int(np.random.randint(100)))
        with h5py.File(self.root/self.names[e],'r',locking=False) as f:
            metadata=validate_file(f)
            rgb=f['rgb'][t];q=select_state(f['state'][t],observation_contract=metadata['observation_contract']);actions=f['action'][t:t+self.chunk]
        n=len(actions); pad=np.arange(self.chunk)>=n
        full=np.zeros((self.chunk,6),np.float32);full[:n]=actions
        return (torch.from_numpy((q-self.qmean)/self.qstd),torch.from_numpy(rgb[None].astype(np.float32)/255),
                torch.from_numpy((full-self.amean)/self.astd),torch.from_numpy(pad))

def load_run(run):
    run=Path(run)
    return json.loads((run/'protocol.json').read_text()),json.loads((run/'normalization.json').read_text())

class TemporalACT:
    """Native older-query-first exponential aggregation, with explicit fill mask."""
    def __init__(self,policy,stats,horizon=100,k=.01):
        self.policy=policy; self.stats=stats; self.horizon=horizon; self.k=k; self.reset()
    def reset(self): self.chunks=[];self.t=0
    def act(self,rgb,state,*,observation_contract):
        qpos=select_state(state,observation_contract=observation_contract)
        device=next(self.policy.parameters()).device
        q=(qpos-np.array(self.stats['qpos_mean']))/np.array(self.stats['qpos_std'])
        with torch.inference_mode():
            pred=self.policy(torch.as_tensor(q,dtype=torch.float32,device=device),
                torch.as_tensor(rgb[:,None],dtype=torch.float32,device=device)/255).cpu().numpy()
        self.chunks.append((self.t,pred))
        self.chunks=[(t,a) for t,a in self.chunks if self.t-t<a.shape[1]]
        values=np.stack([a[:,self.t-t] for t,a in self.chunks])
        weights=np.exp(-self.k*np.arange(len(values)));weights/=weights.sum()
        norm=(values*weights[:,None,None]).sum(0)
        action=norm*np.array(self.stats['action_std'])+np.array(self.stats['action_mean'])
        self.t+=1
        return np.clip(action,-1,1).astype(np.float32)
