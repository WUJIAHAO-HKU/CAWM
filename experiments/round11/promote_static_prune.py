"""Resume only owned trainers at an atomic checkpoint under backend v3."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

B = Path('/opt/qawm-contact')
R = B / 'round11/matched-contact-campaign-v3'
OP = R / 'operations'
PY = str(B / 'envs/train/bin/python')
OWNER = str(B / 'round11/matched_experiment_owner.py')


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    q = p.with_suffix('.tmp')
    q.write_text(json.dumps(value, indent=2))
    q.replace(p)


def processes(role):
    found = []
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = [a.decode() for a in p.read_bytes().split(b'\0') if a]
            supervisor = OWNER in args and args[-1] == role
            worker = (str(R/'source/train_full_joint.py') in args
                      and '--variant' in args
                      and args[args.index('--variant')+1] == role)
            if supervisor or worker:
                found.append(dict(pid=int(p.parent.name), argv=args,
                                  supervisor=supervisor))
        except (OSError, UnicodeDecodeError):
            pass
    return found


def migrate(role, minimum):
    stage = R / 'runs' / role / 'seed0/H1'
    status = read(stage/'status.json')
    if status.get('phase') == 'failed':
        raise RuntimeError(f'{role} failed before promotion: {status.get("error")}')
    if status.get('phase_updates', {}).get('H1', 0) < minimum:
        return False
    kernel = read(stage/'CANONICAL_BACKEND.json')
    if not all(v['accepted'] for v in kernel['checks'].values()):
        raise RuntimeError('Canonical numerical check rejected a signature')
    selected = processes(role)
    if not selected:
        raise RuntimeError(f'{role}: expected owned live process absent')
    receipt = dict(previous_status=status, previous_kernel=kernel,
                   selected_processes=selected, epoch=time.time(),
                   reason='Short-circuit unchanged static training admission before expensive neural screening',
                   architecture_changed=False, data_or_recipe_changed=False)
    for item in sorted(selected, key=lambda x:not x['supervisor']):
        try:
            os.kill(item['pid'], signal.SIGTERM if item['supervisor'] else signal.SIGINT)
        except ProcessLookupError:
            pass
    end = time.time()+30
    while time.time()<end:
        live = []
        for item in selected:
            p = Path('/proc', str(item['pid']), 'cmdline')
            if p.exists() and p.read_bytes():
                live.append(item)
        if not live:
            break
        time.sleep(.5)
    else:
        raise RuntimeError('Owned trainer did not exit; no forced restart')
    receipt['interrupted_status'] = read(stage/'status.json')
    checkpoint = stage/'checkpoint.pt'
    code = ('import json,torch,sys; p=torch.load(sys.argv[1],map_location="cpu",weights_only=False);'
            'print(json.dumps(dict(phase_updates=p["resume"]["phase_updates"],'
            'pending=p["resume"]["pending"],sampler_cursor=p["resume"]["cursor"])))')
    committed = json.loads(subprocess.check_output([PY, '-c', code, str(checkpoint)], text=True))
    if committed['phase_updates']['H1'] < minimum:
        raise RuntimeError('Atomic checkpoint older than observed committed status')
    receipt['checkpoint_resume'] = committed
    receipt['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    save(stage/'status.json', dict(phase='bounded_incomplete', complete=False,
         phase_updates=committed['phase_updates'],
         reason='Resume same atomic optimizer/sampler/RNG checkpoint under backend v3'))
    gpu = '0' if role == 'M0' else '1'
    uuid = subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    deadline = time.time()+60
    while True:
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        if not any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):
            break
        if time.time()>=deadline:
            raise RuntimeError('GPU teardown not complete; restart withheld')
        time.sleep(2)
    stream = (OP/f'static-prune-{role}-owner.log').open('a')
    process = subprocess.Popen(['python3','-u',OWNER,role],stdin=subprocess.DEVNULL,
        stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    receipt['new_owner_pid'] = process.pid
    save(OP/f'static-prune-{role}-resume.json', receipt)
    return True


if __name__ == '__main__':
    with (OP/'static-prune-promotion.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        pending = {'M0':16, 'A2':8}
        for role in list(pending):
            if (OP/f'static-prune-{role}-resume.json').exists():
                del pending[role]
        deadline = time.time()+7200
        try:
            while pending and time.time()<deadline:
                for role, minimum in list(pending.items()):
                    if migrate(role, minimum):
                        del pending[role]
                save(OP/'STATIC_PRUNE_PROMOTION_STATUS.json',
                     dict(phase='awaiting_committed_update' if pending else 'complete',
                          pending=pending, epoch=time.time()))
                if pending:
                    time.sleep(20)
            if pending:
                raise RuntimeError('No next actual optimizer commit within two hours')
        except BaseException as error:
            save(OP/'STATIC_PRUNE_PROMOTION_STATUS.json',
                 dict(phase='failed',error=repr(error),pending=pending,epoch=time.time()))
            raise
