"""One bounded, isolated CPU optimizer step through the frozen real trainer.

The real training checkpoint is read-only. The engineering output intercepts
AdamW only to capture its actual gradients/step and then exits before changing
any formal counters or checkpoints. This is not a formal training update.
"""
from pathlib import Path
import hashlib,json,os,runpy,sys,time

D=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
import torch
torch.set_num_threads(3)
ready=json.loads((T/'READY.json').read_text());checkpoint=T/'runs/M0/seed1/grounding/checkpoint.pt'
source_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
original_step=torch.optim.AdamW.step;started=time.time()

def captured_step(optimizer,*args,**kwargs):
    groups=optimizer.param_groups
    tensors=[p for g in groups for p in g['params']]
    gradients=[None if p.grad is None else p.grad.detach().cpu().clone() for p in tensors]
    before=[p.detach().cpu().clone() for p in tensors]
    result=original_step(optimizer,*args,**kwargs)
    after=[p.detach().cpu().clone() for p in tensors]
    current=json.loads((D/'scientific-run/status.json').read_text())['current']
    value=dict(phase='one_isolated_CPU_grounding_step_recorded',torch_version=torch.__version__,
        source_checkpoint_sha256=source_sha,actual_engineering_optimizer_updates=1,
        formal_optimizer_updates=0,source_checkpoint_modified=False,sample=current,
        parameter_groups=[dict(role=g['qawm_role'],count=len(g['params']),lr=g['lr']) for g in groups],
        gradients=gradients,before=before,after=after)
    torch.save(value,D/'ONE_STEP.pt')
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==source_sha
    small={k:v for k,v in value.items() if k not in ['gradients','before','after']}
    small.update(epoch=time.time(),wall_s=time.time()-started)
    (D/'RESULT.json').write_text(json.dumps(small,indent=2))
    os._exit(0)

torch.optim.AdamW.step=captured_step
args=[str(T/'source/train_full_joint.py'),'--model-source',str(T/'source'),
    '--model-source-sha',ready['source_manifest_sha256'],'--runtime',str(B/'round11/integrated-release-v7-margin2'),
    '--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
    '--campaign',str(T/'campaign'),'--seed','1','--variant','M0','--device','cpu','--phase','grounding',
    '--horizon','1','--burn-in','3','--max-seconds','120','--output',str(D/'scientific-run'),
    '--resume',str(checkpoint)]
for name in ['dataset','labels','quality','events']:
    binding=ready['bindings'][name];args+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
binding=ready['bindings']['rewards'];args+=['--reward-sidecar',binding['path'],'--reward-sha',binding['sha256']]
sys.argv=args
runpy.run_path(args[0],run_name='__main__')
raise RuntimeError('The isolated CPU probe produced no optimizer step')
