"""Carry the user-authorized endpoint protocol into the full-teacher handoff."""
from pathlib import Path
import hashlib,json,runpy,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
(HERE/'native_implementation_patch_v16.py').write_text('"""Same complete neural/physical execution; endpoint-priority QA lives in the runner."""\nfrom native_implementation_patch_v15 import policy_source,driver_source,calibration_source\n',encoding='utf-8')
for stem in ['bind_completed_native','completed_teacher_numerical_preflight','transfer_completed_native']:
 text=(HERE/(stem+'_v15.py')).read_text(encoding='utf-8').replace('V15','V16').replace('v15','v16')
 if stem=='bind_completed_native':
  anchor="manifest=json.loads((package/'source-manifest.json').read_text())";assert text.count(anchor)==1
  text=text.replace(anchor,"shutil.copy2(HERE/'success_priority_episode_runner.py',package/'episode_runner.py')\n"+anchor,1)
  anchor='for name in [*helpers,policy.name,runner.name]:';assert text.count(anchor)==1
  text=text.replace(anchor,"for name in [*helpers,policy.name,runner.name,'episode_runner.py']:",1)
  anchor="plan['planner']=binding(package/'visual-task-formal-mppi.py')";assert text.count(anchor)==1
  text=text.replace(anchor,anchor+"\nplan['native_QA_evaluation_amendment']=admission['success_priority_protocol']\nplan['native_QA_termination']='diagnostic_only; actual failed flags retained; fixed complete-task endpoint unchanged'\n",1)
 elif stem=='transfer_completed_native':
  anchor="helpers=['native_implementation_patch_v14.py'";assert text.count(anchor)==1
  text=text.replace(anchor,"helpers=['success_priority_episode_runner.py','native_implementation_patch_v15.py','native_implementation_patch_v14.py'",1)
 compile(text,stem+'_v16.py','exec');(HERE/(stem+'_v16.py')).write_text(text,encoding='utf-8')

c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 path='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/M0-H5-success-priority-native-v1/SUCCESS_PRIORITY_PROTOCOL.json'
 with s.open(path,'rb') as f:raw=f.read()
 protocol=dict(path=path,sha256=hashlib.sha256(raw).hexdigest());assert json.loads(raw)['same_rule_required_for_all_future_Task2_methods_and_fitting_seeds']
finally:s.close();c.close()
base=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V15_ADMISSION.json').read_text(encoding='utf-8'))
admission=dict(base,schema='qawm-complete-native-endpoint-priority-QA-v16',success_priority_protocol=protocol)
admission['implementation_proofs']=dict(base['implementation_proofs'],user_authorized_success_priority_protocol=protocol)
names=[name for name in base['source_files'] if name not in ['bind_completed_native_v15.py','completed_teacher_numerical_preflight_v15.py']]
names+=['bind_completed_native_v16.py','completed_teacher_numerical_preflight_v16.py','native_implementation_patch_v16.py','success_priority_episode_runner.py']
admission['source_files']={name:sha(HERE/name) for name in names}
(HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V16_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
constructed=runpy.run_path(str(HERE/'transfer_completed_native_v16.py'),run_name='construct_success_priority_source')
for name in constructed['helpers']:assert (HERE/name).is_file(),name
assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in constructed['source']
old=json.loads((HERE/'COMPLETED_NATIVE_V15_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
assert old['phase'] in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']
pid=int(old['pid'])
command=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v15.py')) {throw 'Watcher identity changed'};Stop-Process -Id "+str(pid)+" -ErrorAction Stop;}")
subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
child=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v16.py')],cwd=str(HERE),stdout=(HERE/'completed-native-v16-owner.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
time.sleep(2)
if child.poll() is not None:
 rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v15.py')],cwd=str(HERE),stdout=(HERE/'completed-native-v15-rollback.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
 raise RuntimeError('New waiting watcher failed; previous restored '+str(rollback.pid))
result=dict(pid=child.pid,previous_waiting_watcher=pid,source_sha256=sha(HERE/'transfer_completed_native_v16.py'),
 formal_teacher_budget_unchanged=True,actual_float_QAT_and_native_workers_restarted=False,
 native_QA_diagnostic_only=True,actual_failed_QA_flags_preserved=True,complete_task_endpoint_unchanged=True,
 protocol=protocol,formal_Task2_SR=None,epoch=time.time())
(HERE/'SUCCESS_PRIORITY_COMPLETE_V16_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
