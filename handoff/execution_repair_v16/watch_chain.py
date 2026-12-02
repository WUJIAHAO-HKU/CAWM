"""Finish independent replay and restoration checks after real jobs produce data."""
from pathlib import Path
import json,subprocess,sys,time,traceback
D=Path(__file__).resolve().parent

def run(script,args,log,timeout):
    with (D/log).open('w') as stream:
        return subprocess.run([sys.executable,'-u',str(D/script),*args],stdout=stream,stderr=subprocess.STDOUT,timeout=timeout).returncode

def main():
    deadline=time.monotonic()+36*3600
    while not (D/'task1-scaled-r1/result.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Task1 result absent')
        time.sleep(10)
    task1=json.loads((D/'task1-scaled-r1/result.json').read_text())
    if task1.get('endpoint',{}).get('success') and not (D/'task1-scaled-r2').exists():
        run('task1_native_scaled.py',['--output',str(D/'task1-scaled-r2'),'--compare',str(D/'task1-scaled-r1')],'task1-scaled-r2.log',1800)
    while not (D/'task2-learned-r1/result.json').exists():
        p=json.loads((D/'PIPELINE_STATUS.json').read_text())
        if p.get('state')=='failed':raise RuntimeError('Pipeline stopped: '+str(p.get('error')))
        if (D/'utility.pt').exists() and not (D/'ALLOCATOR_RESUME.json').exists():
            if run('verify_allocator_resume.py',[],'allocator-resume.log',120):raise RuntimeError('Allocator resume failed')
        if time.monotonic()>deadline:raise TimeoutError('Closed-loop result absent')
        time.sleep(10)
    if not (D/'task2-learned-replay-r1').exists():
        run('replay_task2.py',['--source',str(D/'task2-learned-r1'),'--output',str(D/'task2-learned-replay-r1')],'task2-learned-replay-r1.log',7200)
    code=run('audit_chain.py',[],'chain-audit.log',300)
    (D/'WATCH_RESULT.json').write_text(json.dumps(dict(finished=True,strict_check_exit=code,all_passed=code==0),indent=2))
    status=json.loads((D/'PIPELINE_STATUS.json').read_text());status.update(all_passed=code==0,independent_audit='CHAIN_AUDIT.json')
    (D/'PIPELINE_STATUS.json').write_text(json.dumps(status,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as error:
        (D/'WATCH_RESULT.json').write_text(json.dumps(dict(finished=False,all_passed=False,error=repr(error),traceback=traceback.format_exc()),indent=2))
        run('audit_chain.py',['--allow-incomplete'],'chain-audit.log',300)
        raise
