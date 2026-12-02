"""Keep learned MPPI proposals inside the already declared robot domain.

The bounds come from the frozen acquisition geometry, not an object-dependent
controller. Returned actions are never projected or replaced. Native4kHz,
full-rate independent mesh QA and all learned/physical modules remain active.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v28-robot-domain'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    code=r'''from pathlib import Path
import ast,hashlib,json,shutil
R=Path(%r);D=Path(%r);OLD=R/'intermediate-M0-H5-complete-native-v27-observable-MPPI'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
status=json.loads((OLD/'seed202610902/status.json').read_text())
assert status['phase']=='complete_diagnostic_attempt' and status['outcome']=='sensor_calibration_failure'
if D.exists():raise RuntimeError('Preserve previous domain-limited native attempt')
D.mkdir();shutil.copytree(OLD/'package',D/'package');pkg=D/'package'
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json']:
 shutil.copy2(OLD/name,D/name)
plan=json.loads((OLD/'plan.json').read_text())
source=Path(plan['native_scene']['path'])/'source/contact_physics_v1/operating_envelope.py'
constants={}
for node in ast.parse(source.read_text()).body:
 if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
  key=node.targets[0].id
  if key in ['APERTURE_FLOOR_M','APERTURE_CEILING_M','DECLARED_DOWN_EXTENT_M','SUPPORT_CLEARANCE_M']:
   constants[key]=ast.literal_eval(node.value)
assert len(constants)==4
limits=dict(aperture_min_m=constants['APERTURE_FLOOR_M'],aperture_max_m=constants['APERTURE_CEILING_M'],
 command_height_above_support_min_m=constants['DECLARED_DOWN_EXTENT_M']+constants['SUPPORT_CLEARANCE_M'],
 float32_command_guard_m=20e-9)
# This is a retained diagnostic regression, never a policy input or label.
private=OLD/'seed202610902/native/202610902'
before=json.loads((private/'private-control-020.json').read_text());failed=json.loads((private/'private-control-021.json').read_text())
def valid(row):return row['commanded_aperture_m']>=limits['aperture_min_m'] and row['commanded_position_m'][2]>=row['support_top_z_m']+limits['command_height_above_support_min_m']
assert valid(before) and not valid(failed)
proof=dict(phase='existing_robot_domain_violation_reproduced',static_bounds_source=bind(source),limits=limits,
 control20_within_declared_domain=True,control21_outside_declared_domain=True,
 before_tracking_error_m=before['arm_tracking_error_m'],after_tracking_error_m=failed['arm_tracking_error_m'],
 native_physics_robot_telemetry_only_for_isolated_regression=True,model_observation_contract_changed=False)
save(D/'ROBOT_DOMAIN_REGRESSION.json',proof)
helper=pkg/'visual_observability_mppi.py';text=helper.read_text()
text=text.replace('def install(policy,margin_px=8.):','def install(policy,margin_px=8.,robot_domain=None):',1)
old='        pred=original_imagine(belief,actions,**kw);flags=[];ranges=[]'
assert text.count(old)==1
text=text.replace(old,old+';domain_flags=[]',1)
old='            flags.append(visible.all(-1).all(-1))';assert text.count(old)==1
new=old+"""\n            if robot_domain is None:raise RuntimeError('Declared robot command domain required')
            aperture=state.commanded_aperture_m[:,0]
            guard=robot_domain['float32_command_guard_m']
            floor=handle.observation.support_plane_z_m[:,0]+robot_domain['command_height_above_support_min_m']+guard
            command_valid=(aperture>=robot_domain['aperture_min_m']+guard)&(aperture<=robot_domain['aperture_max_m']-guard)
            command_valid &= state.commanded_position_m[:,2]>=floor
            domain_flags.append(command_valid)"""
text=text.replace(old,new,1)
old='        pred.observability_validity=torch.stack(flags,1)';assert text.count(old)==1
text=text.replace(old,old+'\n        pred.robot_domain_validity=torch.stack(domain_flags,1)',1)
old="            margin_px=margin_px,occlusion_prediction_claimed=False))";assert text.count(old)==1
text=text.replace(old,"            robot_command_domain_validity=pred.robot_domain_validity.detach().cpu().tolist(),\n            declared_robot_command_domain=robot_domain,\n"+old,1)
old='        return value,valid&flags.all(1)';assert text.count(old)==1
text=text.replace(old,'        return value,valid&flags.all(1)&pred.robot_domain_validity.all(1)',1)
compile(text,str(helper),'exec');helper.write_text(text)
policy=pkg/'diagnostic_policy.py';text=policy.read_text()
old='        self._observability=visual_observability(self,margin_px=8.)';assert text.count(old)==1
text=text.replace(old,"        self._observability=visual_observability(self,margin_px=8.,robot_domain=plan['declared_robot_command_domain']['limits'])",1)
compile(text,str(policy),'exec');policy.write_text(text)
# Record true bridge/full-rate-QA costs independently from policy timing.
runner=pkg/'run_diagnostic_native.py';text=runner.read_text()
old='            observation=real_step(action)';assert text.count(old)==1
text=text.replace(old,"            bridge_started=time.perf_counter()\n"+old+"\n            with (out/'bridge-control-times.jsonl').open('a') as timing_file:\n                timing_file.write(json.dumps(dict(control=bridge.control,sim_and_full_rate_QA_wall_s=time.perf_counter()-bridge_started,physics_hz=4000,full_rate_QA=True))+'\\n')",1)
compile(text,str(runner),'exec');runner.write_text(text)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in [helper.name,policy.name,runner.name]:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,diagnostic_execution_receipt=bind(policy),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(plan['visual_observability'],source=bind(helper)),
 declared_robot_command_domain=dict(limits=limits,source=bind(source),
  scope='Known acquisition operating domain; not an object-dependent controller or a new hardware-limit claim',
  candidate_and_returned_sequence_checked=True,action_postprojection=False),
 CPU_resource_settings=dict(OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,
  benchmark=bind(R/'full-rate-geometry-CPU-threads-v2/RESULT.json')),
 paired_development_comparison=dict(predecessor=str(OLD),same_checkpoint=True,same_reset_seed=202610902,
  same_physics_and_full_rate_QA=True,new_constraint='Known robot command operating domain',resource_setting='One Torch/BLAS CPU thread'),
 execution_scope='Full H5-complete model DEVELOPMENT; calibrated FOV and known robot command-domain MPPI; unchanged native4kHz/full-rate QA')
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='full_model_domain_limited_native_ready',plan=bind(D/'plan.json'),
 logical_parameters=1098888,robot_domain_regression=proof,formal_SR=None))
name='run_H5_native_development_owner.py';shutil.copy2(OLD/name,D/name)
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'),limits=limits)))
'''%(R,D)
    prepared=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=60))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
        'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
        'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
        'exec "$QAWM_NATIVE_PYTHON" -u '+D+'/run_H5_native_development_owner.py'])
    code="from pathlib import Path;import subprocess,json,time;D=Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),prepared=%r);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch,prepared)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'DOMAIN_NATIVE_V28_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
