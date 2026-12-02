"""Replay the identical recorded native RGB under frozen checkpoints."""
from pathlib import Path
import argparse,gzip,hashlib,importlib.util,json,sys,time,fcntl,subprocess,dataclasses
import numpy as np
D=Path(__file__).resolve().parent
LD=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/learned-budget-v215')
V7=Path('/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106')
def main(a):
    lock=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU busy')
    import torch
    torch.set_num_threads(1)
    plan=json.loads((LD/'PLAN.json').read_text())
    sys.path[:0]=[str(LD),*[plan[k]['path'] for k in ('package','model_source','framework','runtime')]]
    from diagnostic_policy import DiagnosticPolicy,verify_file
    for name in ('rotational_position.py','full_support_position.py'):
        path=verify_file(plan['position_solver_bindings'][name]);spec=importlib.util.spec_from_file_location(name[:-3],path)
        mod=importlib.util.module_from_spec(spec);sys.modules[name[:-3]]=mod;spec.loader.exec_module(mod)
    p=DiagnosticPolicy(plan,device='cuda:0');checkpoint=Path(plan['checkpoint']['path'])
    if a.variant!='M0':
        from qat_export import load_qat
        checkpoint=LD/'contact178.pt' if a.variant=='QAT178' else V7/'qat/contact.pt'
        binding=LD/'QAT_BINDING.json' if a.variant=='QAT178' else V7/'qat/contact-binding.json'
        load_qat(p,checkpoint,binding)
    inputs=torch.load(gzip.open('/root/qawm-execution-repair-v15-20261108/task2-r5/policy-000-failed.pt.gz','rb'),weights_only=False)['inputs']
    o=p.PublicObservation.from_dict({k:torch.as_tensor(v,device='cuda') for k,v in inputs.items()},p.model.cfg.image_size)
    p._observability.update(o)
    with torch.no_grad():b=p.model.observe(o,None,initial_velocity_is_known_zero=True)
    def plain(x):
        if torch.is_tensor(x):return x.cpu().numpy()
        if dataclasses.is_dataclass(x):return {f.name:plain(getattr(x,f.name)) for f in dataclasses.fields(x)}
        if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
        return x
    data=plain(b)
    with gzip.open(D/(a.variant+'-posterior.pt.gz'),'wb') as f:torch.save(data,f)
    fields=['geometry_valid','velocity_valid','object_confidence','goal_confidence','geometry_uncertainty_m','orientation_confidence','visibility_logits','keypoint_pixels']
    report=dict(variant=a.variant,checkpoint=str(checkpoint),sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        outputs={k:np.asarray(data[k]).tolist() for k in fields},physical={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in data['physical'].items()},
        observability=p._observability.records,elapsed=time.time())
    (D/(a.variant+'.json')).write_text(json.dumps(report,indent=2,default=str));print(json.dumps(report,default=str),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('variant',choices=['M0','QAT178','SYNTHETIC']);main(ap.parse_args())
