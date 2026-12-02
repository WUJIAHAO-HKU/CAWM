"""Qualify an actual complete development update, then resume owned trainers.

No partial window, queued job or forward pass can promote this candidate.
A2's current bounded training worker is allowed to finish; only its waiting
supervisor is handed over. QAT/native remain gated on the complete M0 teacher.
"""
from pathlib import Path
import os,signal,time,json,hashlib,subprocess,traceback

B=Path('/opt/qawm-contact/round11')
ROOT=B/'matched-contact-campaign-v5-visual-reference'
RELEASE=B/'canonical-runtime-v15-shared-jaw-response-candidate'
PREFLIGHT=B/'contact-H10-joint-update-preflight-v6-shared-jaw'
OWNER=ROOT/'matched_experiment_owner_v10_shared_jaw.py'
EXPECTED_BACKEND='57e9ebc1f34c35f8deb8358c1184d9be9ce7c5adc94083356b9c92e8b78e375b'
EXPECTED_OWNER='92051b64239c1f0b82ee27a55acf5cb5f7b75027ec65622caa82a86f1573b718'
STATE=B/'SHARED_JAW_ADOPTION_STATUS.json'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def save(**d):write(STATE,dict(d,pid=os.getpid(),epoch=time.time()))
def live(pid,token):
    try:return token.encode() in Path('/proc',str(pid),'cmdline').read_bytes()
    except FileNotFoundError:return False

try:
    if sha(RELEASE/'source-manifest.json')!=EXPECTED_BACKEND or sha(OWNER)!=EXPECTED_OWNER:
        raise RuntimeError('Prepared source binding changed')
    deadline=time.time()+86400
    while time.time()<deadline:
        queue=read(PREFLIGHT/'QUEUE_STATUS.json')
        status=read(PREFLIGHT/'probe/status.json') if (PREFLIGHT/'probe/status.json').exists() else {}
        if queue['phase']=='failed' or status.get('phase')=='failed':
            raise RuntimeError('Full B4/H10 preflight failed; no adoption:'+str(status.get('error',queue.get('error'))))
        if queue['phase']=='complete' and status.get('phase')=='complete':break
        child=queue.get('child_pid')
        if child and not live(child,'contact_H10_joint_update_preflight.py'):
            # The supervisor may be between child teardown and its final save.
            time.sleep(2);queue=read(PREFLIGHT/'QUEUE_STATUS.json')
            if queue['phase']!='complete':raise RuntimeError('Preflight worker exited without a committed complete update')
            continue
        save(phase='awaiting_actual_complete_B4_H10_update',preflight_worker=child,
             actual_optimizer_updates=status.get('actual_optimizer_updates',0),formal_QAT_updates=0)
        time.sleep(15)
    else:raise RuntimeError('Qualification wait deadline reached')
    if status.get('actual_optimizer_updates')!=1 or status.get('H')!=10 or status.get('effective_batch')!=4:
        raise RuntimeError('Requested full B4/H10 update not proven')
    evidence=status.get('evidence',{})
    if len(evidence)!=18 or any(x['nonzero_gradient_tensors']<=0 or x['changed_tensors']<=0 for x in evidence.values()):
        raise RuntimeError('All18 learned groups must have actual gradient and parameter changes')
    if sha(PREFLIGHT/'probe/development-checkpoint.pt')!=status['checkpoint_sha256']:
        raise RuntimeError('Preflight checkpoint binding changed')
    projection=read(B/'contact-joint-velocity-projection-CPU-check.json')
    if len(projection['cases'])!=4 or any(not x['finite_gradients'] or x['relative_error']>=3e-4 for x in projection['cases']):
        raise RuntimeError('Shared-coordinate derivative check failed')
    # Wait for the actual lease-owning preflight supervisor to leave GPU0.
    while live(queue['pid'],'contact-H10-joint-update-preflight-v6-shared-jaw/queue.py'):
        time.sleep(1)
    admission=dict(phase='qualified_for_training_continuation',backend_manifest_sha256=EXPECTED_BACKEND,
        full_joint_update_receipt=str(PREFLIGHT/'probe/status.json'),full_joint_receipt_sha256=sha(PREFLIGHT/'probe/status.json'),
        development_only_update=True,formal_test_or_native_SR=False,NN_architecture_or_recipe_changed=False,
        physical_solver_correction='Consistent baseline/residual certificates and shared prismatic velocity response',
        physical_mechanical_limits_changed=False,epoch=time.time())
    write(RELEASE/'ADMISSION.json',admission)
    # Preserve old checkpoints and allow the already running A2 block to exit
    # at its own bound. The new owner waits on that exact existing worker.
    old_a2=476611;token=str(ROOT/'matched_experiment_owner_v9_early.py')
    if live(old_a2,token):
        args=Path('/proc',str(old_a2),'cmdline').read_bytes().split(b'\0')
        if b'A2' not in args:raise RuntimeError('A2 supervisor identity mismatch')
        os.kill(old_a2,signal.SIGTERM)
        for _ in range(50):
            if not live(old_a2,token):break
            time.sleep(.1)
        else:raise RuntimeError('Owned old supervisor did not release its owner lock')
    started={}
    for role in ['M0','A2']:
        log=(ROOT/'operations'/('%s-owner-v10-shared-jaw.log'%role)).open('a')
        child=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(OWNER),role],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started[role]=child.pid
    save(phase='qualified_and_owners_started',owner_pids=started,admission=admission,
         existing_A2_worker_not_interrupted=True,formal_results_complete=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc(),formal_results_complete=False)
    raise
