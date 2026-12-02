"""Profile the unchanged complete deployment rollout on an unused A100 GPU."""
from pathlib import Path
import fcntl,hashlib,json,math,os,signal,subprocess,sys,time,traceback

D=Path(__file__).resolve().parent
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
status=dict(pid=os.getpid(),formal_SR=None,actual_optimizer_updates=0,engineering_only=True,
 publication_latency_claimed=False,architecture_physics_and_weights_unchanged=True)
def save(**values):
 status.update(values,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(status,indent=2)+'\n');p.replace(D/'STATUS.json')
def bounded(signum,frame):raise TimeoutError('Bounded complete-physics profiling exceeded1200s')
def main():
 lease=None
 try:
  os.environ.update(CUDA_VISIBLE_DEVICES='0',TORCH_COMPILE_DISABLE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  lease=Path('/opt/qawm-contact/leases/gpu0.lock').open('a+')
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  assert not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()),'GPU0 occupied; no launch permitted'
  signal.signal(signal.SIGALRM,bounded);signal.alarm(1200)
  import torch
  torch.set_num_threads(1)
  plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
  sys.path.insert(0,plan['development_source']['path'])
  from diagnostic_policy import DiagnosticPolicy
  package=DiagnosticPolicy(plan,device='cuda:0');model=package.model
  assert sum(p.numel() for p in model.parameters())==1098888 and int(model.world_optimizer_steps)==620
  def digest():
   h=hashlib.sha256()
   for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
   return h.hexdigest()
  before=digest();save(phase='replay_declared_visual_history',GPU=torch.cuda.get_device_name(),other_GPU_apps=apps,
   CPU_quota_cores=2,torch=str(torch.__version__),checkpoint=plan['checkpoint'],NN_weights_sha256=before)
  source=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101';belief=None
  with torch.no_grad():
   for index in range(46):
    raw=torch.load(source/('public-observation-%03d.pt'%index),map_location='cpu',weights_only=True)
    observation=package.PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()},model.cfg.image_size)
    package._observability.update(observation)
    belief=model.observe(observation,belief,initial_velocity_is_known_zero=index==0)
  assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
  fixture=json.loads((S/'deferred-sync-A100-v67/NOMINAL_PLAN_FIXTURES.json').read_text())['rows']['45']['sequence']
  sequence=torch.tensor(fixture,device='cuda:0').float()[:1]
  gen=torch.Generator(device='cuda:0').manual_seed(2026112146)
  proposals=(sequence[None]+.35*torch.randn(16,1,5,device='cuda:0',generator=gen)).clamp(-1,1);proposals[0]=sequence
  b=belief.repeat_interleave(16)
  save(phase='warmup_complete_B16_H1_rollout',frame=45,batch=16,horizon=1)
  with torch.no_grad():model.imagine(b,proposals)
  torch.cuda.synchronize();save(phase='profiling_complete_B16_H1_rollout')
  from torch.profiler import profile,ProfilerActivity
  start=time.perf_counter()
  with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False,with_stack=False) as prof:
   with torch.no_grad():prediction=model.imagine(b,proposals)
   torch.cuda.synchronize()
  wall=time.perf_counter()-start
  rows=[]
  for e in prof.key_averages():
   rows.append(dict(name=e.key,count=e.count,self_cpu_time_total_us=e.self_cpu_time_total,
    cpu_time_total_us=e.cpu_time_total,self_device_time_total_us=e.self_device_time_total,device_time_total_us=e.device_time_total))
  by_cpu=sorted(rows,key=lambda r:r['self_cpu_time_total_us'],reverse=True)
  by_gpu=sorted(rows,key=lambda r:r['self_device_time_total_us'],reverse=True)
  (D/'OPERATOR_PROFILE.json').write_text(json.dumps(dict(rows=rows,top_self_CPU=by_cpu[:40],top_self_GPU=by_gpu[:40],profile_wall_s=wall),indent=2)+'\n')
  assert digest()==before and len(prediction.states)==1
  save(phase='complete',profile_wall_s=wall,top_self_CPU=by_cpu[:15],top_self_GPU=by_gpu[:15],
   total_operator_records=len(rows),NN_weights_unchanged=True,model_physics_class=type(model.physics).__name__,
   interpretation='Engineering hotspot localization only. Shared CPU quota with independent QAT and profiler overhead exclude publication timing.')
 except BaseException as e:
  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
 finally:
  if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
if __name__=='__main__':main()
