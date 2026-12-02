"""Execute the repaired observer/integration profile with the same frozen model."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118)
try:
    code=r'''from pathlib import Path
import json,time,os,signal,subprocess
S=Path(__DEST__);P=Path('/opt/data/private/qawm_assembly');job=S/'jobs/M0-H10-contact-v6-U10'
assert not (S/'CONTACT_REPAIR_V6_ACTIVATION.json').exists()
plan=json.loads((job/'plan.json').read_text());assert 'contact-root-v6' in plan['package']['path']
assert plan['checkpoint']['sha256']=='705162c079d26e2fb3b5b57cc48ed2701e112597da685eb8c2a842a9a26b2059'
state=json.loads((S/'EVALUATION_STATUS.json').read_text());pid=state['pid'];worker=state.get('worker_pid')
cmd=Path('/proc')/str(pid)/'cmdline';assert cmd.exists() and b'fixed10_native_evaluation_owner_io_v4.py' in cmd.read_bytes()
record=dict(reason='Execute demonstrated grasp-stage observer and cross-candidate numerical fixes with unchanged weights',
    superseded_status=state,new_job=job.name,checkpoint=plan['checkpoint'],all_partial_raw_actions_preserved=True,
    interrupted_development_prefix_not_a_completed_SR_result=True,training_interrupted=False,epoch=time.time())
for old in (S/'jobs').iterdir():
    if not (old/'plan.json').exists():continue
    p=json.loads((old/'plan.json').read_text())
    if p['split']=='development' and p['package']!=plan['package']:
        flag=old/'DEVELOPMENT_SUPERSEDED.json'
        if not flag.exists():flag.write_text(json.dumps(record,indent=2))
os.kill(pid,signal.SIGSTOP)
if worker:
    q=Path('/proc')/str(worker)/'cmdline'
    if q.exists() and b'run_diagnostic_native.py' in q.read_bytes() and str(S).encode() in q.read_bytes():
        os.kill(worker,signal.SIGINT);deadline=time.time()+20
        while q.exists() and time.time()<deadline:time.sleep(.2)
        if q.exists():os.kill(worker,signal.SIGTERM)
os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
deadline=time.time()+10
while (Path('/proc')/str(pid)/'cmdline').exists() and time.time()<deadline:time.sleep(.2)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(S/'fixed10_native_evaluation_owner_io_v4.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(S/'evaluation-owner-contact-v6.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record['new_owner_pid']=p.pid
(S/'CONTACT_REPAIR_V6_ACTIVATION.json').write_text(json.dumps(record,indent=2))
doc=P/'Mini/doc';(doc/'fixed10_contact_repair_v6_activation_20261102.json').write_text(json.dumps(record,indent=2))
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Execute the contact-root-v6repair with unchanged frozen weights\n\n'
        'The ordinary native owner now prioritizes M0-H10-contact-v6-U10, using the same705162c0checkpoint with actual100H1/10H5/10H10updates. The previous inference-profile prefixes and failures are preserved, including the early-H10geometry failure at28controls. Their incomplete prefixes are not completed SRsamples. All pending developer jobs with older inference packages are marked superseded; their frozen plans and raw records are not rewritten. M0and A2use the same repaired profile for subsequent paired development. Both A100trainers remain active. Success criteria, nominal resets, native600Hzphysics, H5/K16/I1budget, RGB/proprioception input contract and complete world-model architecture remain unchanged. The first repaired native episode must still demonstrate actual grasp, lift, transport, release and stable placement.\n')
print(json.dumps(dict(pid=p.pid,job=job.name,checkpoint=plan['checkpoint'],previous_job=state.get('job'),previous_controls=state.get('current',{}).get('executed_controls'),formal_SR=None)))
'''.replace('__DEST__',repr(S))
    v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45).strip().splitlines()[-1])
    (H/'GRASP_CONTACT_REPAIR_V6_ACTIVATION.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
