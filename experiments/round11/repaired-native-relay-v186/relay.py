"""Bounded local relay from immutable training exports into the native queue."""
from pathlib import Path
import hashlib,json,msvcrt,shlex,sys,time,traceback,os

D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
F='/opt/qawm-contact/round11/rigid-position600-v182'
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
state=dict(pid=os.getpid(),schema='qawm-repaired-checkpoint-native-relay-v186',transfers=[],formal_SR=None)
def save(**values):
    state.update(values,epoch=time.time());p=D/'RELAY_STATUS.json';q=p.with_suffix('.pending');q.write_text(json.dumps(state,indent=2));q.replace(p)
lock=(D/'relay.lock').open('a+b');lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)

def copy(source,target,left,right):
    mkdir(target,right.rsplit('/',1)[0]);digest=hashlib.sha256()
    with source.open(left,'rb') as inp,target.open(right+'.pending','wb') as out:
        inp.prefetch(source.stat(left).st_size,max_concurrent_requests=16)
        out.set_pipelined(True)
        while True:
            chunk=inp.read(1024*1024)
            if not chunk:break
            digest.update(chunk);out.write(chunk)
    target.posix_rename(right+'.pending',right)
    return digest.hexdigest()

def main():
    deadline=time.time()+12*3600
    for name,digest in json.loads((D/'SOURCE_FILES.json').read_text()).items():
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,name
    while time.time()<deadline:
        a=n=None
        try:
            a=connection('10.103.9.37',50791);left=a.open_sftp();available=[]
            for variant in ['M0','A2','A1','A3']:
                for horizon in [10,5,1]:
                    # Intermediate main-model evaluation aids development;
                    # matched ablations enter when their full600 model is ready.
                    if variant!='M0' and horizon!=10:continue
                    root=F+'/exports/'+variant+'/H'+str(horizon)
                    try:export=read(left,root+'/EXPORT.json')
                    except FileNotFoundError:continue
                    available.append((variant,horizon,root,export))
                    break
            if not available:save(phase='waiting_first_completed_repaired_stage')
            else:
                n=connection('219.223.181.7',25118);right=n.open_sftp()
                for variant,horizon,root,export in available:
                    key=variant+'-H'+str(horizon)+'-'+export['checkpoint']['sha256']
                    done=D/(key+'.json')
                    if done.exists():continue
                    save(phase='validating_actual_export',variant=variant,horizon=horizon)
                    command=['/opt/qawm-contact/envs/train/bin/python',F+'/export_receipt_v185.py','--variant',variant,'--horizon',str(horizon)]
                    verified=json.loads(execute(a,shlex.join(command),timeout=60))
                    job=S+'/jobs/%s-rigid-position-v186-development-H%d'%(variant,horizon)
                    mkdir(right,job)
                    for source,target in [('checkpoint','checkpoint.pt'),('receipt','training-receipt.json')]:
                        binding=verified[source]
                        digest=copy(left,right,binding['path'],job+'/'+target)
                        if digest!=binding['sha256']:raise RuntimeError('Transferred checkpoint or receipt digest differs')
                    command=['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python',S+'/rigid-position-v182/bind_native_v186.py','--variant',variant,'--horizon',str(horizon),'--split','development']
                    bound=json.loads(execute(n,shlex.join(command),timeout=60))
                    record=dict(key=key,verified=verified,bound=bound,epoch=time.time())
                    done.write_text(json.dumps(record,indent=2));state['transfers'].append(record)
                    save(phase='repaired_stage_in_native_queue',variant=variant,horizon=horizon)
                right.close()
            left.close()
        except (AssertionError,RuntimeError) as error:
            save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
        except Exception as error:
            # Connection loss is an observation failure, never a reason to
            # restart remote trainers or count an episode as a task failure.
            save(phase='retrying_connection',error=repr(error))
        finally:
            if a:a.close()
            if n:n.close()
        time.sleep(30)
    save(phase='bounded_relay_complete_remote_jobs_continue')

if __name__=='__main__':main()
