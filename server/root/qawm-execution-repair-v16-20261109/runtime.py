"""Bound full learned runtime; scene imports cannot select another policy module."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import dataclasses,gzip,hashlib,importlib.util,json,sys,time
import numpy as np
D=Path(__file__).resolve().parent
SCENE=Path('/root/blockdata/qawm-task2-vdw-eval-v226')
LD=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/learned-budget-v215')
BASE=LD.parents[1]/'task2-baseline-sticky-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
def create_scene(out):
    sys.path[:0]=[str(SCENE),str(LD)]
    from boot import create
    from evaluate import Online
    # Isaac may release the file lease just before its CUDA context disappears.
    # Retry only that explicit startup condition; never stop another GPU process.
    for attempt in range(13):
        try:
            b=create(SimpleNamespace(root=BASE,development=True),out);break
        except RuntimeError as error:
            if str(error)!='GPU occupied; no jobs interrupted' or attempt==12:raise
            time.sleep(5)
    return Online(b)
def create_policy(seed,output):
    import torch
    torch.set_num_threads(1)
    plan=json.loads((LD/'PLAN.json').read_text());sys.path[:0]=[str(LD),plan['package']['path']]
    # Verify the collection package and instantiate its class, not the similarly
    # named class cached during scene initialization (which installs a stage rule).
    policy_module=load_module('v16_bound_diagnostic_policy',Path(plan['package']['path'])/'diagnostic_policy.py')
    policy_module.verify_source(plan['package'])
    for name in ('rotational_position.py','full_support_position.py'):
        load_module(name[:-3],policy_module.verify_file(plan['position_solver_bindings'][name]))
    plan['executor_agreement_receipt']=str(Path(output).resolve()/'executor-agreement.json')
    p=policy_module.DiagnosticPolicy(plan,device='cuda:0')
    p.plan=dict(p.plan,episode_seeds=[seed],split='development')
    from qat_export import load_qat
    exe,receipt=load_qat(p,LD/'contact178.pt',LD/'QAT_BINDING.json')
    if hasattr(p.planner,'_transport_horizon_allocator'):
        raise RuntimeError('Stage-rule allocator leaked into the learned runtime')
    p.reset(seed)
    receipt.update(policy_module=str(Path(policy_module.__file__).resolve()),policy_module_sha256=sha(policy_module.__file__),stage_rule_disabled=True)
    return p,exe,receipt
def host(x):
    import torch
    if dataclasses.is_dataclass(x):return {f.name:host(getattr(x,f.name)) for f in dataclasses.fields(x)}
    if torch.is_tensor(x):return x.detach().cpu().numpy()
    if isinstance(x,dict):return {k:host(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [host(v) for v in x]
    return x
def save(path,data):
    import torch
    with gzip.open(path,'wb',compresslevel=1) as f:torch.save(host(data),f)
def potential(env):
    # Simulator diagnostics are offline utility labels, never policy features.
    e=env.e;pos=e.ball.data.root_pos_w[0].cpu().numpy()/e.u
    goal=env.b.goal_center;xy=np.linalg.norm(pos[:2]-goal[:2]);height=max(0.,pos[2]-e.support_top_z_m-25e-6)
    distance=np.linalg.norm(env.servo.mounts().mean(0)-pos)
    near=float(np.exp(-(xy/20e-6)**2))
    return float(-xy/150e-6-.25*min(distance/350e-6,2.)+.2*min(height/25e-6,1.)*(1-near)+near*np.exp(-height/5e-6))
def state(env):
    value=env.e.ball.data.root_state_w[0].cpu().numpy().copy()
    value[:3]/=env.e.u;value[7:10]/=env.e.u
    return np.r_[value,env.servo.mounts().ravel(),env.aperture].tolist()
