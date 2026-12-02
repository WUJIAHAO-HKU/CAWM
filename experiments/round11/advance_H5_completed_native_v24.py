"""Qualify the fixed H5 milestone and automatically execute the next DEV reset.

The completed teacher, formal training, QAT owners and their source stay fixed.
No faster integration candidate is used unless it passes the same TRAIN test;
the unchanged fine solver is the explicit fallback, never a failed flag override.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R+'/adaptive-predictor-sweep-v1'
S=R+'/adaptive-predictor-H5-complete-v2-r2'
TRACK=R+'/temporal-RGB-geometry-candidate-v2'
D=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB'


def generated_stager():
    text=(HERE/'stage_H5_memory_safe_native_development.py').read_text(encoding='utf-8')
    text=text.replace("S=R+'/adaptive-predictor-sweep-v1'","S=R+'/adaptive-predictor-H5-complete-v2-r2'")
    text=text.replace("D=R+'/intermediate-M0-H5-native-v23-r2-memory-safe'","D=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB'")
    text=text.replace("if result.get('phase')!='complete':raise RuntimeError('Wait for the actual completed adaptive prediction experiment')",
        "if result.get('phase') not in ('complete','failed'):raise RuntimeError('Wait for actual numerical qualification terminal state')")
    text=text.replace("valid=[v for v in result['results'] if v.get('prediction_resolution_criteria_passed')]",
        "valid=[v for v in result.get('results',[]) if v.get('prediction_resolution_criteria_passed')]")
    text=text.replace("if not valid:raise RuntimeError('No adaptive numerical candidate passed its unchanged accuracy/physical criteria')",
        "baseline=result.get('results',[{}])[0] if result.get('results') else {}\n        valid=valid or [dict(near_substep_s=.0005,forecast_wall_s_including_shape_checks=float('inf'),scope='Original declared fine solver, no coarse admission')]")
    text=text.replace("        baseline=result['results'][0]\n",'')
    text=text.replace("        if fastest['forecast_wall_s_including_shape_checks']>=baseline['forecast_wall_s_including_shape_checks']:\n            raise RuntimeError('No measured engineering prediction speed improvement')\n",'')
    text=text.replace('H5=48','H5=100').replace('48 H5','100 H5')
    token="name='first_plan_executor_agreement_memory_safe.py';shutil.copy2(D/name,package/name);manifest['files'][name]=sha(package/name)"
    addition="""
tracking_root=R/'temporal-RGB-geometry-candidate-v2'
tracking_tests=json.loads((tracking_root/'MEASUREMENT_TESTS.json').read_text())
tracking_replay=json.loads((tracking_root/'RESULT.json').read_text())
assert tracking_tests['phase']=='passed_measured_translation_and_missing_evidence_checks'
assert tracking_replay['phase']=='complete' and tracking_replay['fresh_valid_frames']==tracking_replay['frames']==18
assert tracking_replay['checkpoint_sha256']==sha(S/'checkpoint.pt')
assert sha(tracking_root/'temporal_rgb_keypoint_candidate.py')==tracking_tests['source_sha256']==tracking_replay['source_sha256']
name='temporal_rgb_keypoint_candidate.py';shutil.copy2(tracking_root/name,package/name);manifest['files'][name]=sha(package/name)
save(D/'TEMPORAL_RGB_BINDING.json',dict(source=binding(package/name),measurement_checks=binding(tracking_root/'MEASUREMENT_TESTS.json'),
    retained_development_replay=binding(tracking_root/'RESULT.json'),new_training_updates=0,formal_admitted=False,
    measurement_source='Current RGB optical flow or current CNN pixel; both cameras and all stereo gates retained'))
"""
    assert text.count(token)==1
    text=text.replace(token,token+addition,1)
    token="anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)';assert text.count(anchor)==1"
    assert text.count(token)==1
    text=text.replace(token,token+"\ntext=text.replace(anchor,\"        from temporal_rgb_keypoint_candidate import install as temporal_RGB\\n        self._temporal_RGB_tracker=temporal_RGB(self.model)\\n\"+anchor,1)",1)
    token="text=text.replace(\"record['adaptive_integration']=executor_copy.deepcopy(self._adaptive_integration)\",\"record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)\")"
    assert text.count(token)==1
    text=text.replace(token,token+"\ntext=text.replace(\"        record['physics_optimization']=dict(self._optimization_counters)\",\"        record['temporal_RGB_measurement']=__import__('copy').deepcopy(self._temporal_RGB_tracker.records[-1:])\\n        record['physics_optimization']=dict(self._optimization_counters)\",1)",1)
    text=text.replace("numerical_development=q,visual_geometry_adapter=geometry,", "numerical_development=q,visual_geometry_adapter=geometry,temporal_RGB_geometry_binding=binding(D/'TEMPORAL_RGB_BINDING.json'),")
    text=text.replace("output=ROOT/'seed202610901'","output=ROOT/'seed202610902'")
    text=text.replace("'--seed','202610901'","'--seed','202610902'")
    text=text.replace("(HERE/'H5_MEMORY_SAFE_NATIVE_V23_DEPLOY.json')","(HERE/'H5_COMPLETE_TEMPORAL_NATIVE_V24_DEPLOY.json')")
    compile(text,'generated_H5_complete_native_v24.py','exec')
    return text


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        checks=read(s,TRACK+'/MEASUREMENT_TESTS.json')
        replay=read(s,TRACK+'/RESULT.json')
        assert checks['phase']=='passed_measured_translation_and_missing_evidence_checks'
        assert replay['phase']=='complete' and replay['fresh_valid_frames']==18
        try:s.stat(S)
        except IOError:mkdir(s,S)
        else:raise RuntimeError('Preserve existing numerical attempt')
        previous=read(s,OLD+'/SOURCE_MANIFEST.json');source={}
        for name,digest in previous['files'].items():
            if name.startswith('run_'):continue
            with s.open(OLD+'/'+name,'rb') as inp:raw=inp.read()
            assert hashlib.sha256(raw).hexdigest()==digest,name
            if name=='evaluate_predictor_substep_candidates.py':
                content=raw.decode().replace('for near in [.0005,.001,.002]:','for near in [.0005,.002]:')
                raw=content.encode()
            if name.endswith('.py'):compile(raw,name,'exec')
            with s.open(S+'/'+name,'wb') as out:out.write(raw)
            source[name]=hashlib.sha256(raw).hexdigest()
        copy_code=r'''from pathlib import Path
import os,shutil
old=Path(%r);new=Path(%r);checkpoint=Path(%r)
shutil.copy2(checkpoint,new/'checkpoint.pt')
shutil.copytree(old/'data',new/'data',copy_function=os.link)
for name in ['dataset-manifest.json','labels-manifest.json']:shutil.copy2(old/name,new/name)
'''%(OLD,S,R+'/H5-complete-visual-replay-v1/checkpoint.pt')
        execute(c,'python3 -c '+shlex.quote(copy_code))
        raw=json.dumps(dict(schema='qawm-fixed-H5-complete-numerical-qualification-v2',files=source),indent=2).encode()
        with s.open(S+'/SOURCE_MANIFEST.json','wb') as out:out.write(raw)
        binding=read(s,OLD+'/BINDINGS.json')
        for name,value in binding['inputs'].items():
            if value['path'].startswith(OLD+'/'):value['path']=S+value['path'][len(OLD):]
        checkpoint_keys=[name for name,value in binding['inputs'].items() if value['path']==S+'/checkpoint.pt']
        assert len(checkpoint_keys)==1,checkpoint_keys
        binding['inputs'][checkpoint_keys[0]]=dict(path=S+'/checkpoint.pt',sha256=replay['checkpoint_sha256'],
            source='fixed completed H5 milestone; actual world updates=200')
        binding['inputs']['own_source_manifest']=dict(path=S+'/SOURCE_MANIFEST.json',sha256=hashlib.sha256(raw).hexdigest())
        with s.open(S+'/BINDINGS.json','w') as out:out.write(json.dumps(binding,indent=2))
        queue=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
D=Path(__file__).resolve().parent;child=None
state=dict(phase='waiting_exclusive_native_GPU',pid=os.getpid(),formal_SR=None)
def save(**v):
 state.update(v,epoch=time.time());(D/'queue-status.json').write_text(json.dumps(state,indent=2))
def interrupt(*_):raise KeyboardInterrupt('Bounded numerical qualification')
signal.signal(signal.SIGTERM,interrupt)
try:
 with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
  deadline=time.time()+1800
  while time.time()<deadline:
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   save();time.sleep(5)
  else:raise TimeoutError('Numerical qualification GPU wait expired')
  child=subprocess.Popen([os.environ['QAWM_NATIVE_PYTHON'],'-u',str(D/'evaluate_predictor_substep_candidates.py')],
    pass_fds=(lease.fileno(),),stdout=(D/'evaluation.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='qualifying_actual_H5_complete_numerics',worker_pid=child.pid)
  rc=child.wait(timeout=900);save(phase='complete' if rc==0 else 'failed',returncode=rc)
finally:
 if child is not None and child.poll() is None:
  child.terminate();child.wait(timeout=30)
'''
        with s.open(S+'/run_H5_complete_qualification_owner.py','w') as out:out.write(queue)
        launcher='\n'.join(['cd '+P,'source scripts/local_runtime.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
            'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
            'exec "$QAWM_NATIVE_PYTHON" -u '+shlex.quote(S+'/run_H5_complete_qualification_owner.py')])
        launch="import pathlib,subprocess,json;D=pathlib.Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(pid=p.pid)))"%(S,launcher)
        deployed=json.loads(execute(c,'python3 -c '+shlex.quote(launch)))
    finally:s.close();c.close()
    started=time.time()
    def local(**v):
        value=dict(phase='waiting_actual_numerical_qualification',qualification_owner=deployed,
            next_trial=D,elapsed_s=time.time()-started,formal_SR=None,epoch=time.time(),**v)
        (HERE/'H5_COMPLETE_NATIVE_V24_PIPELINE.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    deadline=time.time()+1200
    while time.time()<deadline:
        c=connection('219.223.181.7',25118);s=c.open_sftp()
        try:
            try:result=read(s,S+'/status.json')
            except IOError:result={}
            try:owner=read(s,S+'/queue-status.json')
            except IOError:owner={}
        finally:s.close();c.close()
        local(qualification=result.get('phase'),owner_phase=owner.get('phase'))
        if owner.get('phase') in ('complete','failed'):
            if result.get('phase') not in ('complete','failed'):
                raise RuntimeError('Qualification worker ended without an actual result; inspect failure before native launch')
            text=generated_stager();path=HERE/'generated_H5_complete_native_v24.py'
            path.write_text(text,encoding='utf-8')
            namespace={'__file__':str(path),'__name__':'actual_fixed_H5_native_stager'}
            exec(compile(text,str(path),'exec'),namespace)
            namespace['main']()
            local(qualification=result['phase'],owner_phase=owner['phase'],handoff='actual_native_owner_started')
            return
        time.sleep(10)
    raise TimeoutError('Bounded actual qualification wait expired')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
