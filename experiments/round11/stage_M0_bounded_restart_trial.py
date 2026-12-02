"""Prepare real M0 replay and bounded restart; let the active A2 trial finish."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/M0-H5-feasibility-restart-native-v1'

def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import json,hashlib,shutil,os
R=Path(%r);D=Path(%r);old=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB'
if D.exists():raise RuntimeError('Preserve prior M0 restart experiment')
D.mkdir();shutil.copytree(old/'package',D/'package')
for name in ['checkpoint.pt','training-receipt.json','TRAINING_PROTOCOL.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:
 source=Path(json.loads((old/'plan.json').read_text())['checkpoint']['path']) if name=='checkpoint.pt' else old/name
 os.link(source,D/name) if name=='checkpoint.pt' else shutil.copy2(source,D/name)
shutil.copy2(old/'run_H5_native_development_owner.py',D/'run_H5_native_development_owner.py')
def relocate(v):
 if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
 if isinstance(v,list):return [relocate(x) for x in v]
 if isinstance(v,str) and v.startswith(str(old)+'/'):return str(D)+v[len(str(old)):]
 return v
plan=relocate(json.loads((old/'plan.json').read_text()));plan['checkpoint']=dict(path=str(D/'checkpoint.pt'),sha256=hashlib.sha256((D/'checkpoint.pt').read_bytes()).hexdigest())
(D/'base-plan.json').write_text(json.dumps(plan,indent=2));print('prepared')
'''%(R,D)
  execute(c,'python3 -c '+shlex.quote(code),timeout=30)
  for name in ['feasibility_restart_mppi.py','replay_terminal_MPPI_restart.py','coordinate_bounded_restart_trial.py']:
   raw=(HERE/name).read_bytes();compile(raw,name,'exec')
   target=D+'/package/'+name if name=='feasibility_restart_mppi.py' else D+'/'+name
   with s.open(target,'wb') as f:f.write(raw)
  code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);pkg=D/'package';policy=pkg/'diagnostic_policy.py'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
text=policy.read_text();anchor="        from first_plan_executor_agreement_memory_safe import install as install_first_check"
assert text.count(anchor)==1
text=text.replace(anchor,"        from feasibility_restart_mppi import install as restart_search\n        self._search_restart=restart_search(self.planner,maximum_restarts=1,diagnostics=lambda:dict(constraints=self._observability.records[-1:]))\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
m=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','feasibility_restart_mppi.py']:m['files'][name]=sha(pkg/name)
(pkg/'source-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
plan=json.loads((D/'base-plan.json').read_text())
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['diagnostic_execution_receipt']=dict(path=str(policy),sha256=sha(policy))
plan['planning_feasibility_restart']=dict(source=dict(path=str(pkg/'feasibility_restart_mppi.py'),sha256=sha(pkg/'feasibility_restart_mppi.py')),
 maximum_restarts=1,candidates_per_bank=16,maximum_candidate_banks=2,all_extra_rollout_cost_included=True,
 scope='Development-only optimizer restart; full native300-control task and model are unchanged')
(D/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'),model_checkpoint=plan['checkpoint'],GPU_jobs_started=0)))
'''%D
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
  code=r'''from pathlib import Path
import json,os,signal,subprocess,time
R=Path(%r);D=Path(%r);C=R/'native-CPU-grounding-offload-v1'
status=json.loads((C/'STATUS.json').read_text());assert status['phase']=='awaiting_idle_native_GPU_lease_and_CPU_capacity' and not status.get('children')
pid=status['pid'];args=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0');assert str(C/'native_CPU_grounding_owner.py').encode() in args
(C/'PRIORITY_M0_RESTART_TRIAL_DEFERRAL.json').write_text(json.dumps(dict(previous=status,trial=str(D),actual_CPU_updates=0,resume_in_trial_finally=True),indent=2))
os.kill(pid,signal.SIGTERM);time.sleep(1)
P='/opt/data/private/qawm_assembly'
command='cd '+P+' && source scripts/local_runtime.sh && source scripts/activate_graphics.sh && export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:$LD_LIBRARY_PATH" && export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python" && exec "$QAWM_NATIVE_PYTHON" -u '+str(D/'coordinate_bounded_restart_trial.py')
p=subprocess.Popen(['bash','-c',command],stdout=(D/'coordinator.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),A2_native_interrupted=False,CPU_seed_jobs_paused_before_start=True);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(R,D)
  result.update(json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30)))
  (HERE/'M0_BOUNDED_RESTART_NATIVE_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()

if __name__=='__main__':main()
