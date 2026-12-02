"""Launch the full model with a separately qualified camera-observability rule."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v27-observable-MPPI'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    proof=read(s,R+'/visual-observability-MPPI-v1/CAMERA_MOTION_PROOF.json')
    if proof['phase']!='qualified_public_rigid_camera_motion':raise RuntimeError('Actual public camera-mount proof required')
    code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);OLD=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI';QA=R/'visual-observability-MPPI-v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
if D.exists():raise RuntimeError('Existing native attempt must be preserved')
D.mkdir();shutil.copytree(OLD/'package',D/'package');pkg=D/'package'
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json']:
 shutil.copy2(OLD/name,D/name)
proof=json.loads((QA/'CAMERA_MOTION_PROOF.json').read_text())
assert proof['phase']=='qualified_public_rigid_camera_motion'
assert sha(QA/'visual_observability_mppi.py')==proof['source_sha256']
shutil.copy2(QA/'visual_observability_mppi.py',pkg/'visual_observability_mppi.py')
manifest=json.loads((pkg/'source-manifest.json').read_text())
policy=pkg/'diagnostic_policy.py';text=policy.read_text()
anchor='        from first_plan_executor_agreement_memory_safe import install as install_first_check'
assert text.count(anchor)==1
text=text.replace(anchor,'        from visual_observability_mppi import install as visual_observability\n        self._observability=visual_observability(self,margin_px=8.)\n'+anchor,1)
anchor='        first=self.belief is None;self.sync();start=time.perf_counter();encoded=None;error=None'
assert text.count(anchor)==1
text=text.replace(anchor,'        self._observability.update(o)\n'+anchor,1)
anchor="        record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)"
assert text.count(anchor)==1
text=text.replace(anchor,"        record['visual_observability']=__import__('copy').deepcopy(self._observability.records)\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
for name in [policy.name,'visual_observability_mppi.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((OLD/'plan.json').read_text())
package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,diagnostic_execution_receipt=bind(policy),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(source=bind(pkg/'visual_observability_mppi.py'),camera_motion_proof=bind(QA/'CAMERA_MOTION_PROOF.json'),
  corner_margin_px=8.,physical_step_flags_modified=False,all_learned_modules_and_physical_constraints_retained=True,
  hidden_object_state_used=False,occlusion_prediction_claimed=False),
 paired_development_comparison=dict(predecessor=str(OLD),same_checkpoint=True,same_reset_seed=202610902,
  same_RGB_tracking=True,same_numerical_solver=True,new_planning_constraint='Predicted object corners remain inside both calibrated camera images'),
 execution_scope='Full H5-complete model DEVELOPMENT; complete physical predictions plus calibrated image observability constraint',
 formal_SR_authorized=False,formal_qualification=False)
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='observable_full_model_development_prepared',logical_parameters=1098888,plan=bind(D/'plan.json'),
 current_camera_motion_proof=proof,formal_SR=None))
name='run_H5_native_development_owner.py';shutil.copy2(OLD/name,D/name)
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'))))
'''%(R,D)
    prepared=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=60))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
        'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
        'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
        'exec "$QAWM_NATIVE_PYTHON" -u '+D+'/run_H5_native_development_owner.py'])
    code="from pathlib import Path;import subprocess,json,time;D=Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),phase='queued_behind_current_exclusive_numerical_worker',prepared=%r);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch,prepared)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'OBSERVABLE_NATIVE_V27_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
