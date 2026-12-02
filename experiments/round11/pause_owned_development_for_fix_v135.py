"""Preserve the stalled development attempt and free its GPU for repairs."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
code=r'''
from pathlib import Path
import os,json,time,signal
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance');F=S/'transport-speed-v135';F.mkdir(exist_ok=True)
def save(p,v):
 t=p.with_suffix('.pending');t.write_text(json.dumps(v,indent=2));t.replace(p)
def process(pid):
 try:
  p=Path('/proc')/str(pid);stat=(p/'stat').read_text().rsplit(')',1)[1].split()
  return {'cmd':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(),'state':stat[0],'start_ticks':stat[19]}
 except FileNotFoundError:return None
active=json.loads((S/'EVALUATION_STATUS.json').read_text());owner=active['pid'];worker=active['worker_pid'];J=S/'jobs'/active['job'];T=J/('seed'+str(active['seed']))
assert active['job']=='M0-public-stop-recorded-v128-development-H10'
latest=json.loads((T/'public-completion-monitor.jsonl').read_text().splitlines()[-1]);assert not latest['trigger']
assert latest.get('estimated_xy_error_m',0)>1e-5,'Let an actually finishing task score before repair'
op,wp=process(owner),process(worker)
assert op and 'fixed10_native_evaluation_owner_public_stop_v128.py' in op['cmd'];assert wp and '/package-public-stop-recorded-v128/run_diagnostic_native.py' in wp['cmd']
record={'epoch':time.time(),'user_instruction':'解决搬运停滞和规划速度','phase':'interrupting_owned_stalled_development_for_actual_repairs','owner_pid':owner,'worker_pid':worker,'old_owner_process':op,'old_worker_process':wp,'latest_public_monitor':latest,'old_plan':str(J/'plan.json'),'all_raw_recordings_retained':True,'independent_tests_untouched':True,'A100_training_untouched':True}
save(F/'OWNED_DEVELOPMENT_HANDOFF.json',record)
save(J/'DEVELOPMENT_SUPERSEDED.json',{'schema':'qawm-user-authorized-transport-speed-repair-v135','epoch':time.time(),'reason':record['user_instruction'],'interrupted_stalled_development_is_not_success':True})
os.kill(owner,signal.SIGTERM)
deadline=time.time()+100
while time.time()<deadline:
 a,b=process(owner),process(worker)
 if (not a or a['state']=='Z') and (not b or b['state']=='Z'):break
 time.sleep(2)
else:raise RuntimeError('Owned supervisor has not completed bounded cleanup')
status=json.loads((T/'status.json').read_text())
if not (T/'PAIRED_ATTEMPT.json').exists():
 save(T/'PAIRED_ATTEMPT.json',{'episode_seed':active['seed'],'success':False,'outcome':'user_requested_transport_speed_repair_interruption','executed_controls':status.get('executed_controls',0),'actual_status':status,'all_recordings_retained':True,'formal_SR':None,'epoch':time.time()})
record.update(phase='owned_development_stopped_gpu_available_for_repair',actual_status=status,epoch=time.time());save(F/'OWNED_DEVELOPMENT_HANDOFF.json',record)
print(json.dumps({'phase':record['phase'],'controls':status.get('executed_controls'),'owner':owner,'worker':worker}))
'''
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp();F='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/transport-speed-v135'
 # A bounded remote helper survives the local SSH read timeout.
 try:s.mkdir(F)
 except IOError:pass
 with s.open(F+'/pause_owned_development.py','w') as f:f.write(code)
 launch="from pathlib import Path;import subprocess,json;F=Path(%r);p=subprocess.Popen(['python3',str(F/'pause_owned_development.py')],stdout=(F/'handoff.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps({'pid':p.pid}))"%F
 result=json.loads(execute(c,'python3 -c '+shlex.quote(launch)))
 (L/'OWNED_REPAIR_HANDOFF_START_V135.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
finally:c.close()
