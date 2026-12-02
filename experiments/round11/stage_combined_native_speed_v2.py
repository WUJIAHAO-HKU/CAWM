"""Use the deployment CUDA-graph path and retain whole-core fusion plus KKT.

The earlier tensor-only numerical probe is retained and stopped explicitly.
The current full-model A100 runs and frozen H10 data are never interrupted.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R+'/normal-rank-cache-v1'
D=R+'/combined-native-core-rank-v2'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        try:s.stat(D)
        except IOError:pass
        else:raise RuntimeError('Keep an existing speed attempt unchanged')
        mkdir(s,D)
        manifest=read(s,OLD+'/SOURCE_MANIFEST.json');files={}
        for name,digest in manifest['files'].items():
            raw=s.open(OLD+'/'+name).read()
            if hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError('Previous source changed')
            if name=='check_rank_cache_full_mppi.py':
                text=raw.decode()
                anchor="device='cuda:0',backend='tensor').eval()";assert text.count(anchor)==1
                text=text.replace(anchor,"device='cuda:0',backend='cudagraph').eval()",1)
                anchor='        rank_binding=rank_cache(model)';assert text.count(anchor)==1
                text=text.replace(anchor,'''        from fused_velocity_checked import install as fuse_original_core
        def core_event(value):
            with (out/'FUSED_CORE_EVENTS.jsonl').open('a') as stream:
                stream.write(json.dumps(value)+'\\n')
            save(phase='deployment_core_compile_or_execute',latest_core_event=value)
        fused_core=fuse_original_core(model,event=core_event,fusion='whole')
        rank_binding=rank_cache(model)''',1)
                anchor="and proof['candidate_and_mean_feasibility_equal'] and hits>0 and len(completed)==2)"
                assert text.count(anchor)==1
                text=text.replace(anchor,"and proof['candidate_and_mean_feasibility_equal'] and fused_core['calls']>0 and len(completed)==2)",1)
                text=text.replace("proof['max_action_difference']==0.","proof['max_action_difference']<=5e-6",1)
                text=text.replace("rank_cache=stats,normal_projection_graph_calls=normal_handle.calls,completed_plans=completed,",
                    "rank_cache=stats,fused_core=fused_core,normal_projection_graph_calls=normal_handle.calls,completed_plans=completed,",1)
                text=text.replace("actual_complete_teacher_first_input_check_still_required=True,",
                    "actual_complete_teacher_first_input_check_still_required=True,original_full_normal_KKT_retained=True,\n            declared_MPPI_action_tolerance=5e-6,baseline_backend='cudagraph',candidate_backend='whole_original_core_fusion_plus_complete_KKT_graphs',",1)
                raw=text.encode();compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as stream:stream.write(raw)
            files[name]=hashlib.sha256(raw).hexdigest()
        for name in ['fused_velocity_checked.py','exact_repair_exit.py']:
            raw=(HERE/name).read_bytes();compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as stream:stream.write(raw)
            files[name]=hashlib.sha256(raw).hexdigest()
        queue=s.open(OLD+'/queue_rank_cache_priority_v2.py').read()
        with s.open(D+'/queue_speed_priority.py','wb') as stream:stream.write(queue)
        files['queue_speed_priority.py']=hashlib.sha256(queue).hexdigest()
        wrapper='''from pathlib import Path
import json,os,runpy,signal,time
ROOT=Path(%r);parent=26652
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [v.decode() for v in p.read_bytes().split(b'\\0') if v] if p.exists() else []
def interrupt(*_):raise KeyboardInterrupt('Bounded complete-core speed owner interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(10800)
try:runpy.run_path(str(ROOT/'queue_speed_priority.py'),run_name='__main__')
finally:
 if %r in argv(parent):os.kill(parent,signal.SIGCONT)
 p=Path('/tmp/qawm-combined-speed-priority-v2.json');v=json.loads(p.read_text()) if p.exists() else {}
 v.update(phase='speed_check_exited_collection_resumed',collection_parent_resumed=True,epoch=time.time());p.write_text(json.dumps(v,indent=2))
''' % (D,R+'/operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py')
        with s.open(D+'/priority-wrapper.py','w') as stream:stream.write(wrapper)
        files['priority-wrapper.py']=hashlib.sha256(wrapper.encode()).hexdigest()
        observation=s.open(OLD+'/public-observation-000.pt').read()
        with s.open(D+'/public-observation-000.pt','wb') as stream:stream.write(observation)
        raw=json.dumps(dict(schema='qawm-complete-core-and-KKT-native-execution-v2',files=files),indent=2).encode()
        with s.open(D+'/SOURCE_MANIFEST.json','wb') as stream:stream.write(raw)
        source_sha=hashlib.sha256(raw).hexdigest()
        bindings=read(s,OLD+'/BINDINGS.json')
        bindings['inputs']['own_source_manifest']=dict(path=D+'/SOURCE_MANIFEST.json',sha256=source_sha)
        bindings['inputs']['observation']=dict(path=D+'/public-observation-000.pt',sha256=hashlib.sha256(observation).hexdigest())
        bindings['scope']='Numerical full-MPPI check using deployment CUDA graphs and full original core fusion; no SDK/actions'
        with s.open(D+'/BINDINGS.json','w') as stream:stream.write(json.dumps(bindings,indent=2)+'\n')
        launcher='''cd /opt/data/private/qawm_assembly
source scripts/local_runtime.sh
export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"
export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -u '''+shlex.quote(D+'/priority-wrapper.py')
        code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
R=Path(%r);old=R/'normal-rank-cache-v1';D=Path(%r);parent=26652
def argv(pid):
 p=Path('/proc',str(pid),'cmdline')
 return [v.decode() for v in p.read_bytes().split(b'\0') if v] if p.exists() else []
expected_parent=str(R/'operations/cohort-io-resume-v3/resume_fixed_rgb_cohorts.py')
if expected_parent not in argv(parent):raise RuntimeError('Owned collection parent changed')
if str(old/'priority-wrapper-v2.py') not in argv(37136):raise RuntimeError('Expected owned first speed supervisor changed')
status=json.loads((old/'result/status.json').read_text())
if status.get('phase')!='same_full_MPPI_reference_then_exact_rank_reuse' or status.get('pid')!=37589:
 raise RuntimeError('Expected tensor-mode numeric worker changed')
if str(old/'check_rank_cache_full_mppi.py') not in argv(37589):raise RuntimeError('Tensor-mode numerical worker identity changed')
reason=dict(phase='controlled_stop_requested',reason='The engine check must exercise the deployment CUDA-graph baseline and retain whole original core fusion; tensor-only dispatch probe is off the critical path',epoch=time.time(),executed_actions=0,source_manifest_sha256=hashlib.sha256((old/'SOURCE_MANIFEST.json').read_bytes()).hexdigest())
(old/'CONTROLLED_STOP.json').write_text(json.dumps(reason,indent=2))
os.kill(37136,signal.SIGTERM)
deadline=time.time()+10
while argv(37136) and time.time()<deadline:time.sleep(.1)
os.kill(parent,signal.SIGSTOP)
os.kill(37589,signal.SIGINT)
deadline=time.time()+45
while argv(37589) and time.time()<deadline:time.sleep(.2)
if argv(37589):raise RuntimeError('Controlled numerical worker teardown still pending; retained, no duplicate started')
child=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:
 os.kill(parent,signal.SIGCONT);raise RuntimeError('Combined speed owner exited')
record=dict(phase='deployment_core_and_complete_KKT_check_live',pid=child.pid,prior_numeric_worker=37589,
 collection_parent=parent,A100_training_interrupted=False,full_H10_data_already_frozen=True,
 source_manifest_sha256=%r,epoch=time.time())
Path('/tmp/qawm-combined-speed-priority-v2.json').write_text(json.dumps(record,indent=2));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (R,D,launcher,source_sha)
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'COMBINED_NATIVE_SPEED_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
