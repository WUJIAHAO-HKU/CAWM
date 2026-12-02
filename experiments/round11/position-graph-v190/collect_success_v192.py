"""Archive the completed repaired400 development trial and its actual overlays."""
from pathlib import Path
import hashlib,json,shlex,sys,time
L=Path(__file__).resolve().parents[1];sys.path.insert(0,str(L))
from transfer_public_targets import connection
from transfer_completed_native import execute
D=L/'repaired-M0-success-v192';D.mkdir(exist_ok=True)
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
J=S+'/jobs/M0-rigid-position-v186-development-H1/seed2026112101'
c=connection('219.223.181.7',25118)
try:
 out=S+'/offline-analysis-v190/M0-repaired400-completed-v192'
 code="from pathlib import Path; p=Path(%r); print(p.exists())"%(out+'/metrics.json')
 if execute(c,'python3 -c '+shlex.quote(code),timeout=10).strip()!='True':
  cmd=['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python',S+'/offline-analysis-v190/export_model_diagnostics_v191.py','--episode',J,'--output',out]
  execute(c,'CUDA_VISIBLE_DEVICES= '+shlex.join(cmd),timeout=120)
 members={name:J+'/'+name for name in ['PAIRED_ATTEMPT.json','termination_record.json','episode-timing.json','evaluation_metrics.json','hardware-and-parameters.json']}
 members.update({name:J+'/visualization-v129/'+name for name in ['VIDEO_READY.json','dualRGB_GRU_contact_graph.mp4','candidate_trajectories_world_model.mp4']})
 members.update({name:out+'/'+name for name in ['metrics.json','per_control.csv']})
 code='''from pathlib import Path
import hashlib,json
m=%r
print(json.dumps({k:dict(path=v,bytes=Path(v).stat().st_size,sha256=hashlib.sha256(Path(v).read_bytes()).hexdigest()) for k,v in m.items()}))'''%members
 manifest=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 s=c.open_sftp()
 for name,binding in manifest.items():
  local=D/name
  if local.exists() and hashlib.sha256(local.read_bytes()).hexdigest()==binding['sha256']:continue
  temporary=local.with_suffix(local.suffix+'.pending')
  with s.open(binding['path'],'rb') as source,temporary.open('wb') as target:
   source.prefetch(binding['bytes'])
   for block in iter(lambda:source.read(1024*1024),b''):target.write(block)
  assert hashlib.sha256(temporary.read_bytes()).hexdigest()==binding['sha256'],name
  temporary.replace(local);print('verified',name,binding['bytes'],flush=True)
 s.close()
 (D/'ARTIFACTS.json').write_text(json.dumps(dict(epoch=time.time(),split='development',checkpoint_updates=400,formal_SR=None,files=manifest),indent=2),encoding='utf-8')
 print('completed',str(D),flush=True)
finally:c.close()
