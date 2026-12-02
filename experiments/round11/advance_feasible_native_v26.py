"""Qualify larger predictor steps, then start a full-model feasible-MPPI pilot.

Native4kHz physics, all contact constraints and trained modules stay fixed.
Only qualified predictor integration candidates enter the new development
package. QAT and the frozen formal trainers are not modified.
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
PRIOR=R+'/adaptive-predictor-H5-complete-v2-r2'
S=R+'/adaptive-predictor-H5-complete-v3-extended'
OLD=R+'/intermediate-M0-H5-complete-native-v25-AR1-MPPI'
D=R+'/intermediate-M0-H5-complete-native-v26-feasible-MPPI'


def stage_native(c,s,result):
    baseline=result['results'][0]
    if result['phase']!='complete' or not baseline['all_fifteen_predicted_steps_valid']:
        raise RuntimeError('Inspect actual numerical qualification; do not launch from partial/missing evidence')
    passed=[row for row in result['results'][1:] if row.get('prediction_resolution_criteria_passed')]
    if not passed:raise RuntimeError('No coarser numerical candidate passed; retain prior qualified package and inspect')
    fastest=min(passed,key=lambda row:row['forecast_wall_s_including_shape_checks'])
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing native attempt')
    code=r'''from pathlib import Path
import hashlib,json,shutil
S=Path(%r);OLD=Path(%r);D=Path(%r);R=D.parent
selected=%r
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
shutil.copytree(OLD/'package',D/'package');package=D/'package'
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json']:
 shutil.copy2(OLD/name,D/name)
manifest=json.loads((package/'source-manifest.json').read_text())
for name in ['predictor_substep_candidate.py','adaptive_predictor_substep_candidate.py']:
 shutil.copy2(S/name,package/name);manifest['files'][name]=sha(package/name)
backtrack=R/'feasible-MPPI-backtracking-v1'
tests=json.loads((backtrack/'BACKTRACKING_TESTS.json').read_text())
assert tests['phase']=='passed_re_evaluated_backtracking_and_all_invalid_rejection'
name='feasible_mppi_backtracking.py';shutil.copy2(backtrack/name,package/name);manifest['files'][name]=sha(package/name)
policy=package/'diagnostic_policy.py';text=policy.read_text()
anchor='        from first_plan_executor_agreement_memory_safe import install as install_first_check'
assert text.count(anchor)==1
text=text.replace(anchor,'        from feasible_mppi_backtracking import install as feasible_update\n        self._feasible_update=feasible_update(self.planner)\n'+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text);manifest['files'][policy.name]=sha(policy)
save(package/'source-manifest.json',manifest)
q=dict(scope='H5-completion full-model predictor DEVELOPMENT; all physical laws and constraints retained',
 prediction_result=bind(S/'status.json'),selected_coarse_substep_s=selected['near_substep_s'],fine_fallback_s=.0005,
 candidate=selected,selection_uses_only_TRAIN_numerical_calibration=True,formal_training_QAT_or_final_evaluation_admitted=False)
save(D/'NUMERICAL_DEVELOPMENT_BINDING.json',q)
plan=json.loads((OLD/'plan.json').read_text())
plan.update(package=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
 development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
 diagnostic_execution_receipt=bind(policy),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),numerical_development=q,
 optimizer_feasibility_update=dict(source=bind(package/'feasible_mppi_backtracking.py'),tests=bind(backtrack/'BACKTRACKING_TESTS.json'),
   all_attempts_full_model_re_evaluated=True,no_physical_flag_override=True),
 execution_scope='Full H5-complete neural model DEVELOPMENT; AR1 MPPI, complete feasibility backtracking and qualified adaptive predictor integration',
 formal_SR_authorized=False,formal_qualification=False)
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='feasible_full_model_native_development_prepared',plan=bind(D/'plan.json'),
 logical_parameters=1098888,first_actual_input_executor_check_required=True,formal_SR=None))
# Reuse the already bounded, lease-aware owner. Its paths derive from the
# new script location; it still runs the full300-control task protocol.
owner=R/'intermediate-M0-H5-complete-native-v24-temporal-RGB/run_H5_native_development_owner.py'
shutil.copy2(owner,D/owner.name)
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'),near_substep_s=selected['near_substep_s'])))
'''%(S,OLD,D,fastest)
    staged=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=60))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
        'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
        'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
        'exec "$QAWM_NATIVE_PYTHON" -u '+shlex.quote(D+'/run_H5_native_development_owner.py')])
    code="import pathlib,subprocess,json,time;D=pathlib.Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),phase='feasible_native_owner_started');(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch)
    deployed=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    deployed['staging']=staged
    (HERE/'FEASIBLE_NATIVE_V26_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')
    print(json.dumps(deployed))


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        old_owner=read(s,OLD+'/OWNER.json')
        if old_owner['phase']!='AR1_native_development_exited':raise RuntimeError('Wait for the actual previous native attempt')
        tests=read(s,R+'/feasible-MPPI-backtracking-v1/BACKTRACKING_TESTS.json')
        assert tests['phase']=='passed_re_evaluated_backtracking_and_all_invalid_rejection'
        try:s.stat(S)
        except IOError:mkdir(s,S)
        else:raise RuntimeError('Preserve existing extended numerical experiment')
        source={}
        for name,digest in read(s,PRIOR+'/SOURCE_MANIFEST.json')['files'].items():
            if name.startswith('run_'):continue
            raw=s.open(PRIOR+'/'+name,'rb').read();assert hashlib.sha256(raw).hexdigest()==digest,name
            if name in ['predictor_substep_candidate.py','adaptive_predictor_substep_candidate.py']:
                text=raw.decode();assert text.count('(.0005,.001,.002)')==1
                text=text.replace('(.0005,.001,.002)','(.0005,.001,.002,.005,.01)',1)
                text=text.replace('Only the three declared numerical-resolution candidates','Only the declared numerical-resolution candidates')
                raw=text.encode()
            elif name=='evaluate_predictor_substep_candidates.py':
                text=raw.decode();assert text.count('for near in [.0005,.002]:')==1
                text=text.replace('for near in [.0005,.002]:','for near in [.0005,.002,.005,.01]:',1)
                text=text.replace('                del model','                del model\n                __import__("gc").collect();torch.cuda.empty_cache()',1)
                raw=text.encode()
            if name.endswith('.py'):compile(raw,name,'exec')
            with s.open(S+'/'+name,'wb') as out:out.write(raw)
            source[name]=hashlib.sha256(raw).hexdigest()
        copy_code=r'''from pathlib import Path
import os,shutil
A=Path(%r);D=Path(%r)
shutil.copytree(A/'data',D/'data',copy_function=os.link)
for name in ['checkpoint.pt','dataset-manifest.json','labels-manifest.json']:shutil.copy2(A/name,D/name)
'''%(PRIOR,S)
        execute(c,'python3 -c '+shlex.quote(copy_code),timeout=60)
        raw=json.dumps(dict(files=source,scope='Extended same full-model predictor numerical qualification; all contact laws/constraints kept'),indent=2).encode()
        with s.open(S+'/SOURCE_MANIFEST.json','wb') as out:out.write(raw)
        binding=read(s,PRIOR+'/BINDINGS.json')
        for value in binding['inputs'].values():
            if value['path'].startswith(PRIOR+'/'):value['path']=S+value['path'][len(PRIOR):]
        binding['inputs']['own_source_manifest']=dict(path=S+'/SOURCE_MANIFEST.json',sha256=hashlib.sha256(raw).hexdigest())
        with s.open(S+'/BINDINGS.json','w') as out:out.write(json.dumps(binding,indent=2))
        owner=s.open(PRIOR+'/run_H5_complete_qualification_owner.py').read().decode()
        with s.open(S+'/run_H5_complete_qualification_owner.py','w') as out:out.write(owner)
        launcher='\n'.join(['cd '+P,'source scripts/local_runtime.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
            'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
            'exec "$QAWM_NATIVE_PYTHON" -u '+shlex.quote(S+'/run_H5_complete_qualification_owner.py')])
        code="import pathlib,subprocess,json;D=pathlib.Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(pid=p.pid)))"%(S,launcher)
        owner_deploy=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    finally:s.close();c.close()
    started=time.time();deadline=started+1200
    while time.time()<deadline:
        c=connection('219.223.181.7',25118);s=c.open_sftp()
        try:
            try:result=read(s,S+'/status.json')
            except IOError:result={}
            try:owner=read(s,S+'/queue-status.json')
            except IOError:owner={}
            record=dict(phase='waiting_actual_extended_numerical_qualification',root=D,
                qualification_phase=result.get('phase'),owner=owner_deploy,owner_phase=owner.get('phase'),
                actual_results=len(result.get('results',[])),elapsed_s=time.time()-started,formal_SR=None)
            (HERE/'FEASIBLE_NATIVE_V26_PIPELINE.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
            if owner.get('phase') in ('complete','failed'):
                if result.get('phase')!='complete':raise RuntimeError('Extended numerical qualification failed; actual logs retained')
                stage_native(c,s,result)
                record.update(phase='qualified_and_actual_native_owner_started')
                (HERE/'FEASIBLE_NATIVE_V26_PIPELINE.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
                return
        finally:s.close();c.close()
        time.sleep(10)
    raise TimeoutError('Extended numerical qualification exceeded its bounded wait')


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
