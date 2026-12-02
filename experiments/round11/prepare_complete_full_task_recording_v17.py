"""Capture every actual task state in the completed-model native handoff."""
from pathlib import Path
import hashlib,json,runpy,subprocess,sys,time
HERE=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
patch='''"""Add passive full-task dual RGB recording to the existing complete model."""
from native_implementation_patch_v16 import policy_source,calibration_source,driver_source as base_driver
from native_implementation_patch_v13 import replace_once
def driver_source(text):
 text=base_driver(text)
 anchor='        real_step=bridge.step'
 text=replace_once(text,anchor,"        from full_task_rgb_recording import install as full_task_recording\\n        bridge._full_task_recording=full_task_recording(bridge,out/'full-task-recording',decisions=300)\\n"+anchor)
 anchor='        record=run_episode(bridge,package,evaluator,seed=a.seed,decisions=300)'
 text=replace_once(text,anchor,anchor+"\\n        bridge._full_task_recording['finalize'](record)")
 compile(text,'<complete-model-passive-whole-task-recording>','exec');return text
'''
compile(patch,'native_implementation_patch_v17.py','exec');(HERE/'native_implementation_patch_v17.py').write_text(patch,encoding='utf-8')
for stem in ['bind_completed_native','completed_teacher_numerical_preflight','transfer_completed_native']:
 text=(HERE/(stem+'_v16.py')).read_text(encoding='utf-8').replace('V16','V17').replace('v16','v17')
 if stem=='bind_completed_native':
  anchor="helpers=['correlated_mppi_candidate.py'";assert text.count(anchor)==1
  text=text.replace(anchor,"helpers=['full_task_rgb_recording.py','correlated_mppi_candidate.py'",1)
 elif stem=='transfer_completed_native':
  anchor="helpers=['success_priority_episode_runner.py'";assert text.count(anchor)==1
  text=text.replace(anchor,"helpers=['full_task_rgb_recording.py','native_implementation_patch_v16.py','success_priority_episode_runner.py'",1)
 compile(text,stem+'_v17.py','exec');(HERE/(stem+'_v17.py')).write_text(text,encoding='utf-8')
base=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V16_ADMISSION.json').read_text(encoding='utf-8'))
admission=dict(base,schema='qawm-complete-native-full-task-original-RGB-recording-v17',
 recording=dict(source_sha256=sha(HERE/'full_task_rgb_recording.py'),expected_controls=300,expected_RGB_frames=301,
  actual_reset_and_post_action_observations=True,success_requires_actual_complete_endpoint=True,
  partial_contact_exploration_does_not_demonstrate_a_complete_grasp_place_task=True,neural_or_physics_or_actions_changed=False))
names=[name for name in base['source_files'] if name not in ['bind_completed_native_v16.py','completed_teacher_numerical_preflight_v16.py']]
names+=['bind_completed_native_v17.py','completed_teacher_numerical_preflight_v17.py','native_implementation_patch_v17.py','full_task_rgb_recording.py']
admission['source_files']={name:sha(HERE/name) for name in names}
(HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V17_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
source=runpy.run_path(str(HERE/'transfer_completed_native_v17.py'),run_name='construct_passive_recording_handoff')
for name in source['helpers']:assert (HERE/name).is_file(),name
assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in source['source']
old=json.loads((HERE/'COMPLETED_NATIVE_V16_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
assert old['phase'] in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']
pid=int(old['pid']);command=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v16.py')) {throw 'Watcher identity changed'};Stop-Process -Id "+str(pid)+" -ErrorAction Stop;}")
subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
child=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v17.py')],cwd=str(HERE),stdout=(HERE/'completed-native-v17-owner.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
time.sleep(2)
if child.poll() is not None:
 rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v16.py')],cwd=str(HERE),stdout=(HERE/'completed-native-v16-rollback.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
 raise RuntimeError('New waiting watcher failed; former restored '+str(rollback.pid))
result=dict(pid=child.pid,previous_waiting_watcher=pid,source_sha256=sha(HERE/'transfer_completed_native_v17.py'),
 actual_complete_teacher_required=True,original_full_task_RGB_recording=admission['recording'],
 active_model_training_or_native_trial_restarted=False,formal_Task2_SR=None,epoch=time.time())
(HERE/'COMPLETE_FULL_TASK_RECORDING_V17_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
