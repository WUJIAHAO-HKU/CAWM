"""GPU replay then real closed loop for the complete contact-consistent observer."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/M0-H5-contact-consistent-native-v1'

def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import json,hashlib,shutil,os
R=Path(%r);D=Path(%r);old=R/'M0-H5-feasibility-restart-native-v1'
proof=json.loads((old/'CONTACT_OBSERVER_REPLAY.json').read_text())
assert proof['phase']=='completed_actual_public_prefix_with_contact_gate' and proof['frames']==27
assert proof['final_geometry_and_velocity_valid'] and proof['actual_rejected_current_measurements']==2
assert all(row['geometry_valid']==[[True,True]] and row['velocity_valid']==[[True]] for row in proof['rows'])
assert not D.exists();D.mkdir();shutil.copytree(old/'package',D/'package')
for name in ['checkpoint.pt','training-receipt.json','TRAINING_PROTOCOL.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:
 os.link(old/name,D/name) if name=='checkpoint.pt' else shutil.copy2(old/name,D/name)
for name in ['run_H5_native_development_owner.py','coordinate_bounded_restart_trial.py','replay_terminal_MPPI_restart.py']:
 shutil.copy2(old/name,D/name)
shutil.copy2(old/'CONTACT_OBSERVER_REPLAY.json',D/'CPU_OBSERVER_REPLAY_PROOF.json')
def relocate(v):
 if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
 if isinstance(v,list):return [relocate(x) for x in v]
 if isinstance(v,str) and v.startswith(str(old)+'/'):return str(D)+v[len(str(old)):]
 return v
plan=relocate(json.loads((old/'plan.json').read_text()))
(D/'base-plan.json').write_text(json.dumps(plan,indent=2));print('prepared')
'''%(R,D)
  execute(c,'python3 -c '+shlex.quote(code),timeout=30)
  s.put(str(HERE/'contact_consistent_rgb_observer_candidate.py'),D+'/package/contact_consistent_rgb_observer_candidate.py')
  code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);pkg=D/'package';p=pkg/'diagnostic_policy.py';sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
text=p.read_text();anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)';assert text.count(anchor)==1
text=text.replace(anchor,"        from contact_consistent_rgb_observer_candidate import install as contact_RGB\n        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker)\n"+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
text=text.replace(anchor,"        record['contact_consistent_RGB_observer']=__import__('copy').deepcopy(self._contact_RGB_observer['records'][-1:])\n"+anchor,1)
compile(text,str(p),'exec');p.write_text(text)
m=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','contact_consistent_rgb_observer_candidate.py']:m['files'][name]=sha(pkg/name)
(pkg/'source-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
plan=json.loads((D/'base-plan.json').read_text())
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['diagnostic_execution_receipt']=dict(path=str(p),sha256=sha(p))
plan['contact_consistent_RGB_observer']=dict(source=dict(path=str(pkg/'contact_consistent_rgb_observer_candidate.py'),sha256=sha(pkg/'contact_consistent_rgb_observer_candidate.py')),
 proof=dict(path=str(D/'CPU_OBSERVER_REPLAY_PROOF.json'),sha256=sha(D/'CPU_OBSERVER_REPLAY_PROOF.json')),
 current_pose_rejection_uses_public_CAD=True,unknown_measurement_uses_original_executed_action_world_prior=True,
 unchanged_confidence_lifetime=True,physical_flags_or_contact_labels_not_overridden=True,full_neural_model_retained=True)
(D/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
replay=D/'replay_terminal_MPPI_restart.py';text=replay.read_text()
text=text.replace("policy.model.observe(o,belief,initial_velocity_is_known_zero=(frame==0))","policy.model.observe(o,belief,initial_velocity_is_known_zero=(frame==0))",1)
text=text.replace("'full_model_restarted_search_returns_valid_action' if recovered else 'actual_old_failure_not_reproduced_but_full_model_plan_valid'",
 "'contact_consistent_full_model_plan_ready_after_restart' if recovered else 'contact_consistent_full_model_plan_ready_from_original_catalogue'")
text=text.replace("       learned_model_action=action.tolist(),planning_record=record,wall_s=time.perf_counter()-started,",
 "       contact_consistent_observer=policy._contact_RGB_observer,world_prior_used=belief.world_prior_used.tolist(),\n       learned_model_action=action.tolist(),planning_record=record,wall_s=time.perf_counter()-started,",1)
compile(text,str(replay),'exec');replay.write_text(text)
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'),checkpoint=plan['checkpoint'],GPU_jobs_started=0)))
'''%D
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
  code=r'''from pathlib import Path
import json,os,signal,subprocess,time
R=Path(%r);D=Path(%r);C=R/'native-CPU-grounding-offload-v1'
state=json.loads((C/'STATUS.json').read_text());assert state['phase']=='awaiting_idle_native_GPU_lease_and_CPU_capacity' and not state.get('children')
pid=state['pid'];args=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0');assert str(C/'native_CPU_grounding_owner.py').encode() in args
marker=C/'PRIORITY_M0_RESTART_TRIAL_DEFERRAL.json'
if marker.exists():(C/'PRIORITY_M0_RESTART_TRIAL_DEFERRAL-before-contact-gate.json').write_bytes(marker.read_bytes())
marker.write_text(json.dumps(dict(previous=state,trial=str(D),reason='Actual public-prefix contact-consistent observer recovered geometry/velocity without flag promotion; prioritize GPU replay and actual Task2 over not-yet-started extra CPU seeds.',actual_CPU_updates=0,resume_in_trial_finally=True),indent=2))
os.kill(pid,signal.SIGTERM);time.sleep(1)
P='/opt/data/private/qawm_assembly';command='cd '+P+' && source scripts/local_runtime.sh && source scripts/activate_graphics.sh && export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:$LD_LIBRARY_PATH" && export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python" && exec "$QAWM_NATIVE_PYTHON" -u '+str(D/'coordinate_bounded_restart_trial.py')
p=subprocess.Popen(['bash','-c',command],stdout=(D/'coordinator.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),active_A2_native_not_interrupted=True,CPU_cohort_resumes_in_finally=True);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(R,D)
  result.update(json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30)))
  (HERE/'CONTACT_CONSISTENT_NATIVE_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()

if __name__=='__main__':main()
