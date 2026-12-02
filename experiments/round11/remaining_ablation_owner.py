"""Train A1/A3 joint stages after A2 releases GPU1; never preempt active work."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
D=B/'round11/remaining-ablations-shared-pretraining-v1'
PY=str(B/'envs/train/bin/python')
MANIFEST=Path(__file__).resolve().parent/'REMAINING_ABLATION_QUEUE_MANIFEST.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    value=dict(value,pid=os.getpid(),epoch=time.time())
    temporary=path.with_suffix('.pending');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def live_args(pid):
    path=Path('/proc',str(pid),'cmdline')
    return [v.decode() for v in path.read_bytes().split(b'\0') if v] if path.exists() else []


def idle_GPU1():
    with (B/'leases/gpu1.lock').open('a+') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        return not any(row.split(',')[0].strip()==uuid for row in apps.splitlines())


def wait_GPU(status,role,stage):
    deadline=time.time()+48*3600
    while not idle_GPU1():
        save(status,dict(phase='waiting_existing_GPU1_work',variant=role,stage=stage,
            inherited_grounding_updates=5000,own_grounding_updates=0,new_updates_in_this_owner=0))
        if time.time()>=deadline:raise TimeoutError('Bounded wait for GPU1 expired')
        time.sleep(30)


def completed_A2():
    owner=T/'operations/A2-owner-status.json';root=T/'runs/A2/seed0/H10'
    if not owner.exists() or read(owner).get('phase')!='complete':return False
    if not (root/'status.json').exists() or not read(root/'status.json').get('complete'):return False
    pid=read(root/'status.json').get('pid')
    # Actual process teardown and the exclusive lease, rather than a status
    # alone, decide whether this queue may use the GPU.
    if pid and any('train_full_joint.py' in value for value in live_args(pid)):return False
    return idle_GPU1()


def train(role,ready,status):
    import torch
    parent=ready['parents'][role]
    if sha(parent['path'])!=parent['sha256'] or sha(parent['lineage_path'])!=parent['lineage_sha256']:
        raise RuntimeError('Shared initialization changed:'+role)
    previous=Path(parent['path']);base=read(T/'READY.json')
    for H in [1,5,10]:
        stage='H'+str(H);out=T/'runs'/role/'seed0'/stage
        phase=None;resume_contract=None
        if H==10:
            phase_path=T/'phase-H10/READY.json';phase=read(phase_path)
            if phase['schema']!='matched-H10-expanded-RGB-phase-v1':raise RuntimeError('Matched H10 phase changed')
            expected=phase['training_entry']
            if sha(expected['path'])!=expected['sha256']:raise RuntimeError('Matched H10 entry changed')
            binder=MANIFEST.parent/'bind_remaining_ablation_H10_parent.py'
            subprocess.run([PY,str(binder),'--role',role,'--phase-ready',str(phase_path),'--parent',str(previous)],check=True)
            resume_contract=T/'phase-H10/parents'/role/'RESUME_AMENDMENT.json'
        release=B/'round11'/('canonical-runtime-v17-exact-normal-graph' if H<10 else 'canonical-runtime-v18-stable-RGB-contact-likelihood')
        if read(release/'ADMISSION.json').get('phase')!='qualified_for_training_continuation':
            raise RuntimeError('The matched numerical backend is not qualified')
        for block in range(1,65):
            checkpoint=out/'checkpoint.pt';old=read(out/'status.json') if (out/'status.json').exists() else {}
            if old.get('complete'):
                actual=torch.load(checkpoint,map_location='cpu',weights_only=True)
                if actual['resume']['phase_updates'][stage]!=100:raise RuntimeError('Actual ablation budget differs')
                break
            if old.get('phase')=='failed':raise RuntimeError('Named ablation failed; preserve and repair:'+str(old.get('error')))
            before=0
            if checkpoint.exists():
                actual=torch.load(checkpoint,map_location='cpu',weights_only=True);before=actual['resume']['phase_updates'][stage]
                resume=checkpoint
            else:resume=previous
            wait_GPU(status,role,stage)
            bindings=base['bindings'] if phase is None else phase['bindings']
            entry=T/'source/train_full_joint.py' if phase is None else Path(phase['training_entry']['path'])
            campaign=T/'campaign' if phase is None else Path(phase['campaign'])
            command=[PY,'-u',str(release/'run_canonical_backend.py'),str(entry),
                '--model-source',str(T/'source'),'--model-source-sha',base['source_manifest_sha256'],
                '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha',ready['runtime_manifest_sha256'],
                '--campaign',str(campaign),'--seed','0','--device','cuda','--gpu','1','--max-seconds','6900',
                '--variant',role,'--variant-source',ready['variant_helper_path'],'--variant-sha',ready['variant_helper_sha256'],
                '--phase','joint','--horizon',str(H),'--burn-in','3','--output',str(out),'--resume',str(resume)]
            if H==10 and not checkpoint.exists():command+=['--resume-amendment',str(resume_contract)]
            for key in ['dataset','labels','quality','events']:
                value=bindings[key];command+=['--'+key,value['path'],'--'+key+'-sha',value['sha256']]
            value=bindings['rewards'];command+=['--reward-sidecar',value['path'],'--reward-sha',value['sha256']]
            save(status,dict(phase='training_named_ablation',variant=role,stage=stage,block=block,
                previous_own_stage_updates=before,inherited_grounding_updates=5000,own_grounding_updates=0,command=command))
            with (D/(role+'-'+stage+'-block'+str(block)+'.log')).open('ab') as log:
                worker=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                save(D/(role+'-'+stage+'-worker.json'),dict(worker_pid=worker.pid,command=command))
                result=worker.wait()
            new=read(out/'status.json')
            if result or new.get('phase')=='failed':
                message=str(new.get('error'))
                if not checkpoint.exists() and ('GPU not idle' in message or 'temporarily unavailable' in message):
                    save(out/('PREFLIGHT_RACE_'+str(block)+'.json'),new)
                    continue
                raise RuntimeError('Named ablation stopped:'+role+' '+stage+' '+message)
            actual=torch.load(checkpoint,map_location='cpu',weights_only=True)
            after=actual['resume']['phase_updates'][stage]
            if after<=before and not new.get('complete'):raise RuntimeError('A full bounded ablation block committed no new updates')
        else:raise RuntimeError('Named ablation block limit reached')
        previous=checkpoint
    save(status,dict(phase='complete',variant=role,checkpoint=str(previous),inherited_grounding_updates=5000,
        own_grounding_updates=0,own_joint_updates=dict(H1=100,H5=100,H10=100),formal_Task2_SR=None))


def main():
    status=D/'QUEUE_STATUS.json'
    with (D/'queue.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            contract=read(MANIFEST)
            for value in contract['inputs'].values():
                if sha(value['path'])!=value['sha256']:raise RuntimeError('A frozen ablation queue input changed')
            ready=read(D/'READY.json')
            if ready['phase']!='shared_grounding_equivalence_passed_and_initialization_parents_frozen':raise RuntimeError('Missing shared pretraining qualification')
            deadline=time.time()+48*3600
            while not completed_A2():
                save(status,dict(phase='waiting_actual_A2_completion_and_GPU1_teardown',
                    roles=['A1','A3'],actual_new_ablation_updates=0,existing_M0_A2_QAT_interrupted=False))
                if time.time()>=deadline:raise TimeoutError('Bounded wait for actual A2 completion expired')
                time.sleep(30)
            for role in ['A1','A3']:
                own=T/'operations'/(role+'-owner-status.json')
                with (T/'operations'/(role+'.lock')).open('a+') as role_lock:
                    fcntl.flock(role_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    save(status,dict(phase='training_remaining_named_ablation',variant=role,owner_status=str(own),
                        inherited_grounding_updates=5000,own_grounding_updates=0))
                    train(role,ready,own)
            save(status,dict(phase='complete',roles=['A1','A3'],formal_SR=None))
        except BaseException as error:
            save(status,dict(phase='failed',error=repr(error),traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
