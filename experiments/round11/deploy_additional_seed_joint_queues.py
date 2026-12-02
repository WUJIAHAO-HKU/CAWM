"""Register real seed1/2 continuation behind actual primary completions."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
D='/opt/qawm-contact/round11/additional-seeds-joint-handoff-v1'

def main():
 c=connection('10.103.9.37',50791);s=c.open_sftp()
 try:
  for name in ['additional_seed_joint_owner.py','bind_additional_seed_H10_parent.py']:s.put(str(HERE/name),D+'/'+name)
  code=r'''from pathlib import Path
import hashlib,json,os,subprocess,time
T=Path(__ROOT_T__);D=Path(__ROOT_D__);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (D/'SOURCE_MANIFEST.json').exists()
owner=(T/'qat_owner_v12_float_entry_binding.py').read_text()
patches=[
 ("'--campaign',str(ROOT/'campaign'),'--seed','0'","'--campaign',str(ROOT/'campaign'),'--seed',STR_SEED"),
 ("teacher=ROOT/'runs/M0/seed0/H10/checkpoint.pt'","teacher=ROOT/'runs/M0'/('seed'+STR_SEED)/'H10/checkpoint.pt'"),
 ("m0_owner=ROOT/'operations/M0-owner-status.json'","m0_owner=ROOT/'operations'/('M0-seed'+STR_SEED+'-owner-status.json')"),
 ("phase_path=ROOT/'phase-H10/READY.json'","phase_path=Path(__file__).resolve().parent/'H10-PHASE-READY.json'"),
 ("save(ROOT/'operations/QAT-actual-teacher-binding.json'","save(ROOT/'operations'/('QAT-seed'+STR_SEED+'-actual-teacher-binding.json')"),
 ("out=ROOT/'QAT/seed0'/name","out=ROOT/'QAT'/('seed'+STR_SEED)/name"),
 ("str(ROOT/'QAT/seed0/calibration/calibrated-initialization.pt')","str(ROOT/'QAT'/('seed'+STR_SEED)/'calibration/calibrated-initialization.pt')"),
 ("('QAT-%s-block%d.log'%(stage,block))","(('QAT-seed'+STR_SEED+'-%s-block%d.log')%(stage,block))"),
 ("parser=argparse.ArgumentParser();parser.add_argument('role',choices=('QAT',));a=parser.parse_args()", "parser=argparse.ArgumentParser();parser.add_argument('role',choices=('QAT',));parser.add_argument('--seed',type=int,choices=[1,2],required=True);a=parser.parse_args();STR_SEED=str(a.seed)"),
 ("status=operations/(a.role+'-owner-status.json')","status=operations/(a.role+'-seed'+STR_SEED+'-owner-status.json')"),
 ("with (operations/(a.role+'.lock')).open('a+') as lock:","with (operations/(a.role+'-seed'+STR_SEED+'.lock')).open('a+') as lock:")]
for old,new in patches:
 assert owner.count(old)==1,old
 owner=owner.replace(old,new,1)
assert '/seed0/' not in owner and 'QAT/seed0' not in owner
compile(owner,'additional_seed_QAT_owner.py','exec');(D/'additional_seed_QAT_owner.py').write_text(owner)
names=['additional_seed_joint_owner.py','bind_additional_seed_H10_parent.py','additional_seed_QAT_owner.py']
for name in names:compile((D/name).read_text(),name,'exec')
manifest=dict(schema='qawm-additional-own-seed-queue-source-v1',files={name:sha(D/name) for name in names},
 actual_primary_training_not_restarted=True,own_seed_and_variant_and_stage_admission_preserved=True,
 priority_primary_QAT_and_A1_A3_retained=True,trainer_numerical_or_neural_math_changed=False,
 source_change_in_H10_admission_only=json.loads((D/'H10-PHASE-READY.json').read_text())['source_admission'])
(D/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+chr(10))
children=[];py='/opt/qawm-contact/envs/train/bin/python'
for gpu in [0,1]:
 p=subprocess.Popen([py,'-u',str(D/'additional_seed_joint_owner.py'),'--gpu',str(gpu)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=(D/('GPU'+str(gpu)+'-owner.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 children.append(dict(GPU=gpu,pid=p.pid))
time.sleep(2)
for v in children:
 status=json.loads((D/('GPU'+str(v['GPU'])+'-STATUS.json')).read_text())
 assert status['phase']=='waiting_actual_primary_completion_and_own_seed_resources',status
 path=Path('/proc')/str(v['pid'])/'cmdline';assert path.exists() and str(D/'additional_seed_joint_owner.py').encode() in path.read_bytes().split(b'\0')
result=dict(phase='two_own_seed_joint_queues_registered_behind_actual_primary_completions',children=children,
 source_manifest_sha256=sha(D/'SOURCE_MANIFEST.json'),config_sha256=sha(D/'CONFIG.json'),
 actual_new_joint_or_QAT_updates=0,training_or_native_workers_restarted=False,epoch=time.time())
(D/'DEPLOY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''.replace('__ROOT_T__',repr(T)).replace('__ROOT_D__',repr(D))
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=40))
  (HERE/'ADDITIONAL_SEED_JOINT_QUEUES_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()
if __name__=='__main__':main()
