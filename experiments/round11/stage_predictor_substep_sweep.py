"""Stage a bounded full-architecture numerical-resolution experiment.

The current native TRAIN episode finishes before the GPU is leased. Current
A100 training, frozen datasets, optimizer budgets and deployed code are untouched.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection, mkdir, read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact/round11'
T=B+'/matched-contact-campaign-v5-visual-reference'
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/predictor-substep-sweep-v2'
NORMAL=R+'/normal-projection-graph-candidate-v6-import-context/source'


def main():
    a=connection('10.103.9.37',50791); n=connection('219.223.181.7',25118)
    src=a.open_sftp(); dst=n.open_sftp()
    try:
        try:dst.stat(D)
        except IOError:pass
        else:raise RuntimeError('Preserve an existing numerical-resolution attempt')
        mkdir(dst,D)
        inputs={}
        def put(raw,path):
            mkdir(dst,str(Path(path).parent).replace('\\','/'))
            with dst.open(path,'wb') as stream:stream.write(raw)
            return dict(path=path,sha256=hashlib.sha256(raw).hexdigest())
        def cross(left,right,expected=None):
            digest=hashlib.sha256()
            mkdir(dst,right.rsplit('/',1)[0])
            with src.open(left,'rb') as stream,dst.open(right,'wb') as output:
                stream.prefetch(src.stat(left).st_size)
                while True:
                    chunk=stream.read(1024*1024)
                    if not chunk:break
                    digest.update(chunk);output.write(chunk)
            value=digest.hexdigest()
            if expected is not None and value!=expected:raise RuntimeError('Bound TRAIN shard changed')
            inputs[right.removeprefix(D+'/')]=dict(path=right,sha256=value,source=left)
        cross(B+'/incoming-H10-readiness-v1/frozen-H5-M0.pt',D+'/checkpoint.pt')
        for kind in ['dataset','labels']:
            left=T+'/phase-H10/data/'+kind+'/manifest.json'
            raw=src.open(left).read();inputs[kind+'_manifest']=put(raw,D+'/'+kind+'-manifest.json')
            episodes=json.loads(raw)['episodes']
            for episode_id in ['2026112001','2026111902']:
                e=next(e for e in episodes if e['episode_id']==episode_id)
                members=[('shard','episode.pt','sha256')] if kind=='dataset' else [
                    ('shard','labels.pt','sha256'),('report','report.json','report_sha256')]
                for field,name,digest in members:
                    cross(T+'/phase-H10/data/'+kind+'/'+e[field],D+'/data/'+episode_id+'/'+name,e[digest])
        old=read(dst,R+'/combined-native-core-rank-v2/BINDINGS.json')
        for name in ['plan','model_source','runtime','framework','normal_graph_source']:
            inputs[name]=old['inputs'][name]
        source={}
        for name in ['evaluate_predictor_substep_candidates.py','predictor_substep_candidate.py']:
            raw=(HERE/name).read_bytes();compile(raw,name,'exec')
            source[name]=put(raw,D+'/'+name)['sha256']
        for name in ['coupled_friction_completion_candidate.py','normal_projection_history_candidate.py',
                     'consistent_residual_certificate_candidate.py','joint_velocity_boundary_candidate.py',
                     'joint_contact_velocity_candidate.py']:
            raw=src.open(B+'/canonical-runtime-v18-stable-RGB-contact-likelihood/'+name).read()
            compile(raw,name,'exec');source[name]=put(raw,D+'/'+name)['sha256']
        queue=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent
R=ROOT.parent;P=R.parents[4];parent=26652
status=dict(phase='waiting_current_public_TRAIN_episode',pid=os.getpid(),formal=False,native_actions=0)
def save(**v):
 status.update(v,epoch=time.time());(ROOT/'queue-status.json').write_text(json.dumps(status,indent=2))
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [v.decode() for v in p.read_bytes().split(b'\0') if v] if p.exists() else []
def interrupt(*_):raise KeyboardInterrupt('Bounded predictor numerical sweep interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(7200)
expected=str(R/'operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py')
child=None;paused=False
try:
 if expected in argv(parent):os.kill(parent,signal.SIGSTOP);paused=True
 for _ in range(720):
  active=[]
  for path in Path('/proc').glob('[0-9]*/cmdline'):
   try:
    args=[v.decode() for v in path.read_bytes().split(b'\0') if v]
    if any(str(R/name/'training_runner.py') in args for name in ['contact-wide-aperture-train-v1','contact-motion-excitation-train-v1']):active.append(int(path.parent.name))
   except (OSError,UnicodeDecodeError):pass
  if not active:break
  save(active_collection_workers=active);time.sleep(5)
 else:raise TimeoutError('Current TRAIN episode exceeded bounded wait')
 lock=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
 for _ in range(360):
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:save(phase='waiting_shared_GPU_lease');time.sleep(5)
 else:raise TimeoutError('Native shared GPU lease did not become available')
 env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
 child=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(ROOT/'evaluate_predictor_substep_candidates.py')],
       env=env,stdout=(ROOT/'evaluation.log').open('ab'),stderr=subprocess.STDOUT)
 save(phase='full_model_numerical_prediction_running',worker_pid=child.pid)
 rc=child.wait(timeout=3300)
 save(phase='numerical_sweep_exited',returncode=rc)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 if paused and expected in argv(parent):os.kill(parent,signal.SIGCONT)
 save(collection_parent_resumed=paused)
'''
        name='run_predictor_sweep_queue.py'
        compile(queue,name,'exec');source[name]=put(queue.encode(),D+'/'+name)['sha256']
        manifest=json.dumps(dict(schema='qawm-full-predictor-numerical-resolution-sweep-v1',files=source),indent=2).encode()
        inputs['own_source_manifest']=put(manifest,D+'/SOURCE_MANIFEST.json')
        binding=dict(inputs=inputs,normal_graph_source=NORMAL,
            windows=[dict(episode_id='2026112001',start=0),dict(episode_id='2026112001',start=10),dict(episode_id='2026111902',start=0)],
            accuracy_criteria=dict(all_fifteen_predicted_steps_valid=True,mean_additional_RGB_error_um_max=1.,
                maximum_additional_RGB_error_um_max=3.,maximum_event_probability_deviation=.05),
            integration_candidates_s=[.0005,.001,.002],native_simulation_hz=4000,control_period_s=.1,
            architecture_or_solver_iterations_changed=False,training_budgets_or_data_changed=False,
            scope='TRAIN-only candidate numerical-resolution prediction test; not admission or formal success')
        put((json.dumps(binding,indent=2)+'\n').encode(),D+'/BINDINGS.json')
        launcher='\n'.join(['cd '+shlex.quote(P),'source scripts/local_runtime.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
            'exec '+P+'/envs/isaac-glibc235/bin/python -u '+shlex.quote(D+'/run_predictor_sweep_queue.py')])
        code='''import json,pathlib,subprocess,time
D=pathlib.Path(%r)
p=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if p.poll() is not None:raise RuntimeError('Numerical sweep queue exited at launch')
value=dict(phase='bounded_numerical_sweep_queued',pid=p.pid,root=str(D),epoch=time.time(),A100_training_unchanged=True)
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''' % (D,launcher)
        result=json.loads(execute(n,'python3 -c '+shlex.quote(code)))
        (HERE/'PREDICTOR_SUBSTEP_SWEEP_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:src.close();dst.close();a.close();n.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
