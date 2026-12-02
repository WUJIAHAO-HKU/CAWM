"""Save full permitted RGB posterior beliefs for matching backend measurements."""
from pathlib import Path
from dataclasses import fields
import sys,os,json,time,fcntl,subprocess,torch
F=Path(__file__).parent;S=F.parent;P=S/'package-public-stop-recorded-v128';sys.path.insert(0,str(P))
from diagnostic_policy import DiagnosticPolicy
torch.set_num_threads(1)
plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text())
lease=Path(plan['native_queue_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
package=DiagnosticPolicy(plan,device='cuda:0');model=package.model
root=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101';previous=None
def packed(belief):
 result={}
 for f in fields(belief):
  value=getattr(belief,f.name)
  if f.name=='physical':result[f.name]={g.name:(getattr(value,g.name).detach().cpu().clone() if torch.is_tensor(getattr(value,g.name)) else getattr(value,g.name)) for g in fields(value)}
  else:result[f.name]=value.detach().cpu().clone() if torch.is_tensor(value) else value
 return result
with torch.no_grad():
 for i in range(49):
  values=torch.load(root/('public-observation-%03d.pt'%i),weights_only=True,map_location='cpu')
  obs=package.PublicObservation.from_dict({k:v.to(package.device) for k,v in values.items()},model.cfg.image_size)
  package._observability.update(obs);previous=model.observe(obs,previous,initial_velocity_is_known_zero=i==0)
  if i in [0,20,23,25,27,28,29,47,48]:torch.save(dict(belief=packed(previous),observation=values,control=i,source='actual public RGB/robot-state history only',checkpoint=plan['checkpoint']),F/('belief-%03d.pt'%i))
  (F/'SNAPSHOT_STATUS.json').write_text(json.dumps(dict(pid=os.getpid(),frame=i,phase='complete' if i==48 else 'observing',epoch=time.time())))
print('Full permitted belief snapshots saved; no candidate actions executed')
