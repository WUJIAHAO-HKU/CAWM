"""Parallel matched M0/A2 training, followed by paired formal QAT on M0."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE=Path('/opt/qawm-contact')
ROOT=BASE/'round11/matched-contact-campaign-v3'
PYTHON=str(BASE/'envs/train/bin/python')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)

def supersede_legacy(role):
    selected=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            values=[v.decode() for v in p.read_bytes().split(b'\0') if v]
            if not values:continue
            supervisor='/opt/qawm-contact/round10/resume_owned_blocks.py' in values and role in values
            m0=(role=='M0' and '/opt/qawm-contact/round10/formal-fast-joint-v1/train_full_joint.py' in values)
            a2=(role=='A2' and '/opt/qawm-contact/round8/training-aot-continuation-release-v1/run_versioned_joint.py' in values
                and any('/formal-fair-worldprior-campaign-v2/A2-seed0/' in v for v in values))
            if supervisor or m0 or a2:selected.append(dict(pid=int(p.parent.name),supervisor=supervisor,argv=values))
        except (OSError,UnicodeDecodeError):pass
    save(ROOT/'operations'/('superseded-'+role+'.json'),dict(reason='Both variants move to the same new contact dataset and fresh matched recipe; old runs preserved',processes=selected,epoch=time.time()))
    for value in sorted(selected,key=lambda v:not v['supervisor']):
        try:os.kill(value['pid'],signal.SIGTERM if value['supervisor'] else signal.SIGINT)
        except ProcessLookupError:pass
    end=time.time()+30
    while time.time()<end and any(Path('/proc',str(v['pid'])).exists() for v in selected):time.sleep(1)
    for value in selected:
        try:os.kill(value['pid'],signal.SIGKILL)
        except ProcessLookupError:pass

def common(ready,gpu):
    args=['--model-source',str(ROOT/'source'),'--model-source-sha',ready['source_manifest_sha256'],
          '--runtime',str(BASE/'round5/integrated-release-v6'),'--runtime-sha','71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',
          '--campaign',str(ROOT/'campaign'),'--seed','0','--device','cuda','--gpu',str(gpu),'--max-seconds','6900']
    for name in ('dataset','labels','quality','events'):
        b=ready['bindings'][name];args+=['--'+name,b['path'],'--'+name+'-sha',b['sha256']]
    b=ready['bindings']['rewards'];args+=['--reward-sidecar',b['path'],'--reward-sha',b['sha256']]
    return args

def train(role,ready,status):
    gpu=0 if role=='M0' else 1
    supersede_legacy(role)
    args=common(ready,gpu)+['--variant',role]
    if role=='A2':
        p=BASE/'round6/formal-main-campaign-v1/ablation_variants.py'
        args+=['--variant-source',str(p),'--variant-sha',sha(p)]
    previous=None
    for phase,h in [('grounding',1),('joint',1),('joint',5),('joint',10)]:
        key='grounding' if phase=='grounding' else 'H'+str(h)
        out=ROOT/'runs'/role/'seed0'/key
        for block in range(1,65):
            old=read(out/'status.json') if (out/'status.json').exists() else {}
            if old.get('complete'):break
            if old.get('phase')=='failed':raise RuntimeError('Scientific trainer failed: '+str(old))
            before=old.get('phase_updates',{}).get(key,0)
            resume=out/'checkpoint.pt' if (out/'checkpoint.pt').exists() else previous
            command=[PYTHON,'-u',str(BASE/'round11/canonical-backend-v2/run_canonical_backend.py'),str(ROOT/'source/train_full_joint.py'),
                     *args,'--phase',phase,'--horizon',str(h),'--burn-in','3','--output',str(out)]
            if resume:command+=['--resume',str(resume)]
            log=ROOT/'operations'/('%s-%s-block%d.log'%(role,key,block));log.parent.mkdir(exist_ok=True)
            save(status,dict(phase='training',variant=role,stage=key,block=block,previous_committed_updates=before,
                            GPU=gpu,command=command,epoch=time.time()))
            with log.open('a') as stream:
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
            new=read(out/'status.json')
            if result.returncode or new.get('phase')=='failed':raise RuntimeError('Training failed: '+str(new.get('error')))
            after=new.get('phase_updates',{}).get(key,0)
            if after<=before and not new.get('complete'):raise RuntimeError('No committed updates in a whole bounded block; inspect actual readiness')
        else:raise RuntimeError('Maximum bounded blocks reached')
        previous=out/'checkpoint.pt'
    save(status,dict(phase='complete',variant=role,checkpoint=str(previous),epoch=time.time()))

def qat(ready,status):
    teacher=ROOT/'runs/M0/seed0/H10/checkpoint.pt'
    m0_owner=ROOT/'operations/M0-owner-status.json'
    while (not (teacher.parent/'status.json').exists() or not read(teacher.parent/'status.json').get('complete')
           or not m0_owner.exists() or read(m0_owner).get('phase')!='complete'):
        save(status,dict(phase='awaiting_matched_full_M0',formal_QAT_updates=0,epoch=time.time()))
        time.sleep(30)
    args=common(ready,0)+['--framework-source',str(BASE/'source-v4-kernel5'),
                         '--teacher',str(teacher),'--teacher-sha',sha(teacher),
                         '--score-source',str(BASE/'formal-main-campaign-v1/formal_mppi.py'),
                         '--score-sha','0f00c0b028f300269385655a24db5ce0516df28f1ffe99ad03fe027a28afc683',
                         '--microbatch','4','--recipes','ordinary,contact']
    entry=ROOT/'QAT/source/train_task_qat.py'
    for stage,name,resume_name in [('calibrate','calibration','calibration-resume.pt'),('fit','fit','paired-resume.pt')]:
        out=ROOT/'QAT/seed0'/name
        for block in range(1,65):
            old=read(out/'status.json') if (out/'status.json').exists() else {}
            if old.get('complete'):break
            if old.get('phase') in ('failed','needs_data'):raise RuntimeError('QAT requires repair: '+str(old))
            # A completed status can precede CUDA teardown. Wait for the owned
            # training process to actually exit before entering QAT's exclusive
            # GPU preflight. The A2 job on GPU1 continues independently.
            while True:
                uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
                if not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):break
                save(status,dict(phase='waiting_completed_teacher_GPU_teardown',stage=stage,epoch=time.time()))
                time.sleep(15)
            command=[PYTHON,'-u',str(BASE/'round11/canonical-backend-v2/run_canonical_backend.py'),str(entry),*args,'--stage',stage,'--output',str(out)]
            if stage=='fit':command+=['--initialization',str(ROOT/'QAT/seed0/calibration/calibrated-initialization.pt')]
            if (out/resume_name).exists():command+=['--resume',str(out/resume_name)]
            save(status,dict(phase='QAT',stage=stage,block=block,command=command,epoch=time.time()))
            with (ROOT/'operations'/('QAT-%s-block%d.log'%(stage,block))).open('a') as stream:
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError('Formal QAT entry failed; actual logs preserved')
        else:raise RuntimeError('QAT block limit reached')
    save(status,dict(phase='complete',formal_QAT_complete=True,epoch=time.time()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('role',choices=('M0','A2','QAT'));a=parser.parse_args()
    operations=ROOT/'operations';operations.mkdir(exist_ok=True)
    status=operations/(a.role+'-owner-status.json')
    with (operations/(a.role+'.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            while not (ROOT/'READY.json').exists():time.sleep(15)
            ready=read(ROOT/'READY.json')
            (qat if a.role=='QAT' else lambda r,s:train(a.role,r,s))(ready,status)
        except BaseException as error:
            save(status,dict(phase='failed',error=repr(error),epoch=time.time()));raise
