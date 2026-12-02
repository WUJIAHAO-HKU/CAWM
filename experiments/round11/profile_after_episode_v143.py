"""Queue a bounded complete-world-model operator profile after the live episode.

No active episode, checkpoint, action or source package is modified. This
instrumented H1 candidate forecast is a development profile, not paper latency.
"""
from pathlib import Path
import fcntl,json,os,signal,subprocess,sys,time,traceback
F=Path(__file__).parent;S=F.parent
sys.path.insert(0,str(S/'package-transport-contactgate-v142'))
from native_output_io import install as install_output_resilience
install_output_resilience(F)
J=S/'jobs/M0-transport-contactgate-v142-development-H10'
status=dict(pid=os.getpid(),phase='queued_after_current_episode',epoch=time.time(),formal_SR=None)
def save(**kw):
 status.update(kw,epoch=time.time());p=F/'OPERATOR_PROFILE.pending';p.write_text(json.dumps(status,indent=2));p.replace(F/'OPERATOR_PROFILE.json')
def main():
 plan=json.loads((J/'plan.json').read_text());lease=Path(plan['native_queue_lock']).open('a+')
 deadline=time.time()+7*3600;last_heartbeat=0
 while time.time()<deadline:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   if time.time()-last_heartbeat>30:save(phase='waiting_live_episode_shared_GPU_lease');last_heartbeat=time.time()
   time.sleep(2);continue
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
  if apps.strip():fcntl.flock(lease,fcntl.LOCK_UN);save(phase='waiting_GPU_cleanup',apps=apps);time.sleep(5);continue
  break
 else:raise TimeoutError('Bounded7h queue expired without interrupting live task')
 signal.alarm(900)
 import torch
 torch.set_num_threads(1)
 sys.path.insert(0,plan['package']['path'])
 from diagnostic_policy import DiagnosticPolicy
 save(phase='restoring_one_frozen_model_without_Isaac')
 policy=DiagnosticPolicy(plan,device='cuda:0');model=policy.model
 assert sum(p.numel() for p in model.parameters())==1098888
 E=J/'seed2026112101';frame=23;belief=None
 with torch.no_grad():
  for index in range(frame+1):
   p=E/('public-observation-%03d.pt'%index)
   raw=torch.load(p,map_location='cpu',weights_only=True)
   observation=policy.PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()},model.cfg.image_size)
   policy._observability.update(observation)
   belief=model.observe(observation,belief,initial_velocity_is_known_zero=index==0)
  data=torch.load(E/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
  record=data['planner_record']['planner'];bank=record['iterations'][-1]['proposals']
  actions=belief.hidden.new_tensor(bank)[:,:1]
  def forecast():return model.imagine(belief.repeat_interleave(len(actions)),actions,mode='hybrid')
  save(phase='warming_original_complete_H1_forecast',frame=frame,candidates=len(actions))
  forecast();torch.cuda.synchronize()
  save(phase='profiling_one_complete_forecast')
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
    record_shapes=False,profile_memory=False,with_stack=False) as profiler:
   with torch.profiler.record_function('qawm_complete_H1_candidate_forecast'):
    started=time.perf_counter();prediction=forecast();torch.cuda.synchronize();elapsed=time.perf_counter()-started
  rows=[]
  for row in profiler.key_averages():
   rows.append(dict(op=row.key,calls=row.count,self_CPU_us=row.self_cpu_time_total,total_CPU_us=row.cpu_time_total,
    self_device_us=getattr(row,'self_device_time_total',getattr(row,'self_cuda_time_total',0)),
    total_device_us=getattr(row,'device_time_total',getattr(row,'cuda_time_total',0))))
  rows.sort(key=lambda row:row['self_device_us'],reverse=True)
  profiler.export_chrome_trace(str(F/'complete-H1-operator-trace.json'))
  save(phase='complete',wall_s_with_profiler=elapsed,top_device=rows[:40],
   top_CPU=sorted(rows,key=lambda row:row['self_CPU_us'],reverse=True)[:40],
   GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint=plan['checkpoint'],source_package=plan['package'],
   all_NN_and_physical_modules_retained=True,optimizer_updates=0,Isaac_started=False,
   actual_actions_executed=0,horizon=1,candidates=len(actions),
   valid_prefixes=int(prediction.step_validity[:,0].sum()),standalone_paper_latency_claim=False,
   timing_scope='Instrumented development operator attribution; one frozen package under shared lease')
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded operator profile expired')))
  signal.alarm(7*3600+900);main()
 except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
