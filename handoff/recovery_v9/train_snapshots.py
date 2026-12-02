"""New synthetic training segment, every committed update saved and resumed."""
from pathlib import Path
from types import SimpleNamespace
import copy,gc,hashlib,json,random,sys,time
import numpy as np
import torch
V7=Path('/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106')
sys.path.insert(0,str(V7));import run_bindings as native
D=Path('/root/qawm-recovery-v9-20261106/training');D.mkdir(parents=True,exist_ok=True)
ORIGIN='synthetic_training_execution';STEPS=2

def cpu(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return type(x)(cpu(v) for v in x)
    return copy.deepcopy(x)
def digest(x):
    h=hashlib.sha256()
    def visit(a):
        if isinstance(a,torch.Tensor):
            a=a.detach().cpu().contiguous();h.update(str((a.dtype,tuple(a.shape))).encode());h.update(a.numpy().tobytes())
        elif isinstance(a,np.ndarray):h.update(str((a.dtype,a.shape)).encode());h.update(a.tobytes())
        elif isinstance(a,dict):
            for k in sorted(a,key=repr):visit(k);visit(a[k])
        elif isinstance(a,(list,tuple)):
            for v in a:visit(v)
        else:h.update(repr(a).encode())
        h.update(b'\0')
    visit(x);return h.hexdigest()
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def set_rng(x):random.setstate(x['python']);np.random.set_state(x['numpy']);torch.set_rng_state(x['torch']);torch.cuda.set_rng_state_all(x['cuda'])
def factory(name):
    if name in ('M0','A1','A2','A3'):
        p=torch.load(V7/f'ablations/{name}.pt',map_location='cpu',weights_only=False)
        m=native.restore_variant(p,runtime_path=native.B['runtime']['path'],runtime_sha256=native.B['runtime']['sha256'],device='cuda')
    else:
        base=torch.load(native.V4/'float/checkpoint.pt',map_location='cpu',weights_only=False);m=native.restore(base,device='cuda')
        p=torch.load(V7/f'qat/{name}.pt',map_location='cpu',weights_only=False)
        exe,_=native.load_qat(SimpleNamespace(model=m,planner=SimpleNamespace(),_static_residual_cache={}),V7/f'qat/{name}.pt',V7/f'qat/{name}-binding.json')
        for entry in exe.layers.values():entry['layer'].forward=entry['fake_forward']
        native.calibration_mode(m,False)
    m.train().requires_grad_(True)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=1e-4,foreach=False)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    return m,opt,scaler,p
def update(m,o,scaler,name):
    o.zero_grad(set_to_none=True)
    # Explicit numerical loss, not a fitted claim about task training.
    scale=random.random()+float(np.random.random())+float(torch.rand((),device='cuda'))
    loss=sum((p.square().mean()+p.mean()*.001*scale) for p in m.parameters())
    if name in ('ordinary','contact'):
        with native.precision_phase(m,'imagination'):
            for profile in ('FP16','W8A8'):
                native.set_precision_profile(m,profile)
                for layer in m.modules():
                    if isinstance(layer,native.ProfileLinear):
                        x=torch.randn(2,layer.in_features,device='cuda')*.1
                        y=layer(x);loss=loss+y.square().mean()*.001
                        if name=='contact':loss=loss+(y[0]-y[1]).square().mean()*.0001
    scaler.scale(loss).backward();scaler.unscale_(o);torch.nn.utils.clip_grad_norm_(m.parameters(),10.)
    scaler.step(o);scaler.update();o.zero_grad(set_to_none=True)
    m.optimizer_steps.add_(1)
    if name in ('ordinary','contact'):m.qat_optimizer_steps.add_(1)
    else:m.world_optimizer_steps.add_(1)
    return float(loss.detach())
def save(name,step,m,o,scaler,base):
    payload=copy.deepcopy(base);payload['state_dict']=cpu(m.state_dict());payload['data_origin']=ORIGIN
    payload['synthetic_segment']=dict(id='v9',branch=name,committed_updates=step,optimizer_initialized_for_new_segment=True,formal=False)
    payload['resume']=dict(phase_updates={'grounding':0,'H1':0,'H5':0,'H10':step},phase_key='H10',optimizer=cpu(o.state_dict()),
      sampler_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),order=list(range(STEPS)),cursor=step,epoch=0,attempts=step,
      pending=0,pending_rows=[],pending_gradients={})
    payload['recovery_state']=dict(rng=rng_state(),grad_scaler=cpu(scaler.state_dict()),scheduler=None,
      schedule_kind='constant learning rate',precision_profile=getattr(getattr(m,'_precision_state',None),'profile',None),
      precision_phase=getattr(getattr(m,'_precision_state',None),'phase',None),schema='v9-new-segment-extension')
    path=D/name/f'step-{step:04d}.pt';path.parent.mkdir(exist_ok=True);torch.save(payload,path)
    return dict(step=step,path=str(path.relative_to(D)),sha256=native.sha(path),model_digest=digest(m.state_dict()),optimizer_digest=digest(o.state_dict()),
      scaler_digest=digest(scaler.state_dict()),rng_digest=digest(payload['recovery_state']['rng']),bytes=path.stat().st_size)
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    report=dict(data_origin=ORIGIN,formal=False,branches={},historical_missing_snapshots_reconstructed=False,steps_per_branch=STEPS)
    for name in ('M0','A1','A2','A3','ordinary','contact'):
        random.seed(902);np.random.seed(902);torch.manual_seed(902);torch.cuda.manual_seed_all(902)
        m,o,s,base=factory(name);rows=[save(name,0,m,o,s,base)];losses=[]
        for step in range(1,STEPS+1):
            loss=update(m,o,s,name);losses.append(loss);rows.append(save(name,step,m,o,s,base))
        del m,o,s,base;gc.collect();torch.cuda.empty_cache()
        checks=[]
        for step in range(STEPS):
            m,o,s,_=factory(name);p=torch.load(D/rows[step]['path'],map_location='cpu',weights_only=False)
            m.load_state_dict(p['state_dict'],strict=True);o.load_state_dict(p['resume']['optimizer']);s.load_state_dict(p['recovery_state']['grad_scaler'])
            set_rng(p['recovery_state']['rng']);loss=update(m,o,s,name)
            expected=rows[step+1]
            ok=(digest(m.state_dict())==expected['model_digest'] and digest(o.state_dict())==expected['optimizer_digest'] and digest(s.state_dict())==expected['scaler_digest'] and digest(rng_state())==expected['rng_digest'] and loss==losses[step])
            assert ok,(name,step)
            checks.append(dict(restored_step=step,next_step=step+1,model_optimizer_scaler_rng_loss_exact=True))
            del m,o,s,p;gc.collect();torch.cuda.empty_cache()
        report['branches'][name]=dict(snapshots=rows,losses=losses,resume_checks=checks,objective='synthetic numerical objective; QAT branches also execute both fakequant profiles')
        (D/'TRAINING_RECOVERY.json').write_text(json.dumps(report,indent=2));print(name,'PASS',flush=True)
    report.update(status='PASS',checkpoints=18,actual_updates=12,resumed_updates=12)
    (D/'TRAINING_RECOVERY.json').write_text(json.dumps(report,indent=2));print('ALL PASS',flush=True)
if __name__=='__main__':main()
