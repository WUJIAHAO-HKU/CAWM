from pathlib import Path
import json,sys,shlex
L=Path(__file__).resolve().parent;sys.path.insert(0,str(L))
from transfer_public_targets import connection
from transfer_completed_native import execute
D='/opt/qawm-contact/round11/continuation600-v175'
files={'continue600_launch_v175.py':'launch.py','continue600_numeric_entry_v175.py':'train_full_joint.py',
 'continue600_owner_v175.py':'owner.py'}
c=connection('10.103.9.37',50791)
try:
 s=c.open_sftp()
 for src,dst in files.items():s.put(str(L/src),D+'/'+dst)
 s.put(str(L/'continue600_numeric_entry_v175.py'),D+'/qat_numeric_entry.py');s.close()
 code=r'''
from pathlib import Path
import ast,hashlib,json,os,subprocess,time
import torch
torch.set_num_threads(1)
D=Path('/opt/qawm-contact/round11/continuation600-v175');B=Path('/opt/qawm-contact')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
assert not (D/'ACTIVATION.json').exists()
config=read(D/'PROTOCOL.json');proof={}
for p in list(D.glob('*.py'))+list((D/'qat-source').glob('*.py')):ast.parse(p.read_text())
for v,e in config['parents'].items():
 p=Path(e['checkpoint']['path']);assert sha(p)==e['checkpoint']['sha256']
 payload=torch.load(p,map_location='cpu',weights_only=True);resume=payload['resume']
 assert all(resume['phase_updates']['H'+str(h)]==100 for h in [1,5,10])
 assert resume['pending']==0
 assert resume['optimizer']['state'] and resume['sampler_rng'] and resume['torch_rng'].numel()>0
 assert payload['training_protocol']['all_active_learned_modules_trainable']
 proof[v]=dict(counts=resume['phase_updates'],parameters=payload['training_protocol']['logical_parameters'],
  optimizer_state_entries=len(resume['optimizer']['state']),checkpoint_sha256=sha(p),pending=resume['pending'])
manifest={str(p.relative_to(D)):sha(p) for p in list(D.glob('*.py'))+list((D/'qat-source').glob('*.py'))}
manifest['PROTOCOL.json']=sha(D/'PROTOCOL.json')
(D/'SOURCE_FILES.json').write_text(json.dumps(manifest,indent=2))
(D/'CPU_PREFLIGHT.json').write_text(json.dumps(dict(epoch=time.time(),models=proof,full_resume_available=True,syntax_valid=True),indent=2))
with (D/'owner.log').open('ab') as log:
 proc=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'owner.py')],cwd=str(B),
  env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(epoch=time.time(),pid=proc.pid,output=str(D),target_float_total=600,target_QAT_per_recipe=600,preflight=proof)
(D/'ACTIVATION.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
'''
 out=execute(c,'/opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=90)
 (L/'CONTINUE600_ACTIVATION_V175.json').write_text(out,encoding='utf-8');print(out)
finally:c.close()
