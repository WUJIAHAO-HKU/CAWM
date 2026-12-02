"""Move the exact execution-speed check to the next native GPU gap.

The current collection episode finishes normally. Fixed remaining seeds resume
automatically after the check; no model architecture, data or update budget changes.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/normal-rank-cache-v1'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        source=s.open(D+'/queue_rank_cache_after_collection.py').read().decode()
        start=source.index('    while time.time()<deadline:\n')
        end=source.index('    # Completed-model native execution remains higher priority',start)
        source=source[:start]+'''    while time.time()<deadline:
        active=[]
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                argv=[v.decode() for v in path.read_bytes().split(b'\\0') if v]
                if any(str(R/name/'training_runner.py') in argv for name in
                    ['contact-motion-excitation-train-v1','contact-wide-aperture-train-v1']):
                    active.append(int(path.parent.name))
            except (OSError,UnicodeDecodeError):pass
        if not active:break
        save(phase='waiting_current_collection_episode_to_finish',active_collection_workers=active)
        time.sleep(5)
    else:raise TimeoutError('Current collection episode did not finish within the bound')
'''+source[end:]
        new=D+'/queue_rank_cache_priority_v2.py';compile(source,new,'exec')
        with s.open(new,'w') as stream:stream.write(source)
        wrapper='''from pathlib import Path
import json,os,runpy,signal,time
ROOT=Path(%r);parent=26652
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [v.decode() for v in p.read_bytes().split(b'\\0') if v] if p.exists() else []
def resume():
 if %r in argv(parent):os.kill(parent,signal.SIGCONT)
def interrupt(*_):raise KeyboardInterrupt('Bounded priority check owner interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(10800)
try:runpy.run_path(str(ROOT/'queue_rank_cache_priority_v2.py'),run_name='__main__')
finally:
 resume()
 p=Path('/tmp/qawm-speed-priority-handoff-v2.json');v=json.loads(p.read_text()) if p.exists() else {}
 v.update(phase='speed_check_owner_exited_collection_resumed',collection_parent_resumed=True,epoch=time.time());p.write_text(json.dumps(v,indent=2))
''' % (D,R+'/operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py')
        with s.open(D+'/priority-wrapper-v2.py','w') as stream:stream.write(wrapper)
        code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
D=Path(%r);parent=26652;old=30900
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [v.decode() for v in p.read_bytes().split(b'\0') if v] if p.exists() else []
if %r not in argv(parent):raise RuntimeError('Expected owned collection coordinator changed')
if str(D/'queue_rank_cache_after_collection.py') not in argv(old):raise RuntimeError('Expected waiting numerical check owner changed')
status=json.loads(Path('/tmp/qawm-normal-rank-cache-queue-v1.json').read_text())
if status['phase']!='waiting_all_fixed_TRAIN_attempts' or (D/'result').exists():raise RuntimeError('An actual numerical check is already active')
os.kill(parent,signal.SIGSTOP)
try:
 os.kill(old,signal.SIGTERM)
 child=subprocess.Popen(['bash','-c',%r],stdout=(D/'priority-owner-v2.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 time.sleep(2)
 if child.poll() is not None:raise RuntimeError('Priority check wrapper exited during launch')
 record=dict(phase='current_episode_finishes_then_speed_check_then_collection_resumes',
  collection_parent_pid=parent,old_waiting_check_owner=old,new_check_owner=child.pid,
  priority_source_sha256=hashlib.sha256((D/'queue_rank_cache_priority_v2.py').read_bytes()).hexdigest(),
  current_collection_worker_interrupted=False,A100_training_interrupted=False,
  direct_positive_label_expansion_not_admitted=True,formal_update_budgets_unchanged=True,epoch=time.time())
 Path('/tmp/qawm-speed-priority-handoff-v2.json').write_text(json.dumps(record,indent=2))
 (D/'PRIORITY_HANDOFF_V2.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
except BaseException:
 if %r in argv(parent):os.kill(parent,signal.SIGCONT)
 raise
''' % (D,R+'/operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py',
            'cd /opt/data/private/qawm_assembly; source scripts/local_runtime.sh; export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:${LD_LIBRARY_PATH:-}"; export PYTHONPATH="/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"; exec /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -u '+shlex.quote(D+'/priority-wrapper-v2.py'),
            R+'/operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'NATIVE_SPEED_PRIORITY_HANDOFF_V2.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
