"""Check a fused inference executor against the actual complete frozen model."""
from pathlib import Path
import fcntl,hashlib,json,math,os,signal,subprocess,sys,time,traceback

D=Path(__file__).resolve().parent
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
state=dict(pid=os.getpid(),formal_SR=None,actual_optimizer_updates=0,engineering_only=True,
 publication_latency_claimed=False,inference_admitted_for_native=False,all_physical_equations_and_checks_retained=True)
def save(**value):
 state.update(value,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(D/'STATUS.json')
def timeout(signum,frame):raise TimeoutError('Bounded fused-QP qualification exceeded2400s')
def main():
 lease=None
 try:
  tool=Path('/opt/qawm-contact/tools/private-native-compiler-v75/READY.json')
  receipt=json.loads(tool.read_text());assert receipt['C_shared_library_smoke'] and receipt['CPP17_shared_library_smoke']
  os.environ.pop('TORCH_COMPILE_DISABLE',None)
  os.environ.update(CC=receipt['CC'],CXX=receipt['CXX'],CUDA_VISIBLE_DEVICES='0',
   TORCHINDUCTOR_CACHE_DIR=str(D/'inductor-cache'),TRITON_CACHE_DIR=str(D/'triton-cache'),
   TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  lease=Path('/opt/qawm-contact/leases/gpu0.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  assert not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()),'GPU0 is occupied'
  signal.signal(signal.SIGALRM,timeout);signal.alarm(2400)
  import torch
  torch.set_num_threads(1)
  import torch._dynamo.config
  assert torch._dynamo.config.disable is False,'A nonempty TORCH_COMPILE_DISABLE string disables compilation'
  from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion
  from exact_fixed_point_contact_v85 import ExactFixedPointContact as FusedTinyQPContact,record_dynamic_source
  from qualify_deferred_residual_v57 import tensors
  compile_receipt=disable_triton_fp_fusion()
  save(phase='private_Triton_compile_smoke',toolchain=dict(path=str(tool),sha256=hashlib.sha256(tool.read_bytes()).hexdigest()),
   GPU=torch.cuda.get_device_name(),other_GPU_work=apps,CPU_quota_cores=2,torch=str(torch.__version__))
  @torch.compile(fullgraph=True,dynamic=False,options={'compile_threads':1,'triton.cudagraphs':False})
  def smoke(x):return x*1.25+x.square()
  x=torch.linspace(-1,1,64,device='cuda:0');assert torch.allclose(smoke(x),x*1.25+x.square(),rtol=0,atol=1e-7)
  assert compile_receipt['calls']>0
  plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
  sys.path.insert(0,plan['development_source']['path'])
  from diagnostic_policy import DiagnosticPolicy
  with record_dynamic_source():package=DiagnosticPolicy(plan,device='cuda:0')
  model=package.model
  assert sum(p.numel() for p in model.parameters())==1098888 and int(model.world_optimizer_steps)==620
  def digest():
   h=hashlib.sha256()
   for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
   return h.hexdigest()
  before=digest();original_getter=model.physics._mathematical_core;handle=original_getter()
  reference=getattr(handle,'reference',getattr(handle,'function',None))
  assert callable(reference),'The actual executor must expose its original tensor function'
  save(phase='private_compiler_and_Triton_smokes_passed',compile_options=compile_receipt,actual_reference_executor=type(handle).__name__)
  fused=FusedTinyQPContact(reference)
  saved_args=[]
  def collect(*args):
   if not saved_args:saved_args.append(tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args))
   return handle(*args)
  source=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101'
  nominal=json.loads((S/'deferred-sync-A100-v67/NOMINAL_PLAN_FIXTURES.json').read_text())['rows']
  sync=lambda:torch.cuda.synchronize()
  def proposals_at(index,horizon):
   sequence=torch.tensor(nominal[str(index)]['sequence'],device='cuda:0').float()[:horizon]
   gen=torch.Generator(device='cuda:0').manual_seed(2026112101+index)
   noise=torch.randn(16,horizon,5,device='cuda:0',generator=gen)
   for j in range(1,horizon):noise[:,j]=.8*noise[:,j-1]+math.sqrt(1-.8**2)*noise[:,j]
   p=(sequence[None]+.35*noise).clamp(-1,1);p[0]=sequence;return p
  def predict(b,a,getter):
   model.physics._mathematical_core=getter;sync();start=time.perf_counter()
   with torch.no_grad():p=model.imagine(b,a)
   sync();return p,time.perf_counter()-start
  belief=None;rows=[];last=None
  save(phase='causal_visual_history',NN_weights_sha256=before,logical_parameters=1098888)
  for index in range(166):
   raw=torch.load(source/('public-observation-%03d.pt'%index),map_location='cpu',weights_only=True)
   obs=package.PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()},model.cfg.image_size)
   package._observability.update(obs)
   with torch.no_grad():belief=model.observe(obs,belief,initial_velocity_is_known_zero=index==0)
   if index not in [0,45,75,120,165]:continue
   assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
   if index==0:
    save(phase='collect_actual_complete_model_core_input',frame=index)
    predict(belief.repeat_interleave(16),proposals_at(0,1),lambda:collect)
    args=saved_args[0]
    with torch.no_grad():reference=handle(*args)
    save(phase='compile_two_original_tiny_QP_functions',source_functions=fused.source_functions)
    with torch.no_grad():actual=fused(*args)
    sync();micro=[];bounds=[1e-11,1e-8,1e-24,1e-24,0,1e-9,1e-9,1e-11,0,1e-24,0]
    for i,(x,y) in enumerate(zip(reference,actual)):
     bitwise=torch.equal(x,y)
     ok=bitwise if not x.is_floating_point() else torch.allclose(x,y,rtol=2e-6,atol=bounds[i])
     micro.append(dict(output=i,bitwise_equal=bitwise,roundoff_comparison_passed=bool(ok),
      dtype=str(x.dtype),max_abs_difference=float((x-y).abs().max()) if x.is_floating_point() else None))
    (D/'MICRO_CORE_COMPARISON.json').write_text(json.dumps(dict(rows=micro,compile_options=compile_receipt,source_functions=fused.source_functions),indent=2)+'\n')
    if not all(r['roundoff_comparison_passed'] for r in micro):raise RuntimeError('Compiled original QP kernel differs beyond the preregistered numerical comparison')
   for batch,horizon in [(1,1),(16,5)]:
    actions=proposals_at(index,horizon)[:batch];b=belief if batch==1 else belief.repeat_interleave(16)
    save(phase='complete_model_reference_prediction',frame=index,batch=batch,horizon=horizon,rows=rows)
    baseline,left_s=predict(b,actions,original_getter);left=tensors(baseline)
    save(phase='complete_model_fused_prediction',frame=index,batch=batch,horizon=horizon,rows=rows)
    candidate,right_s=predict(b,actions,lambda:fused);right=tensors(candidate)
    assert set(left)==set(right)
    different=[];failed=[]
    for name,x in left.items():
     y=right[name];exact=torch.equal(x,y)
     if not exact:different.append(name)
     if not x.is_floating_point():ok=exact
     elif any(t in name for t in ['position_m','tip_m','hand_position','gap_m','lever_m']):
      ulp=(torch.nextafter(x,torch.full_like(x,float('inf')))-x).abs()
      ok=bool(((x-y).abs()<=torch.maximum(2*ulp,torch.full_like(x,1e-12))).all())
     elif 'angular_velocity' in name:ok=torch.allclose(x,y,rtol=2e-6,atol=1e-7)
     elif 'velocity_m_s' in name:ok=torch.allclose(x,y,rtol=2e-6,atol=1e-10)
     elif 'impulse' in name:ok=torch.allclose(x,y,rtol=2e-6,atol=1e-23)
     else:ok=torch.allclose(x,y,rtol=2e-6,atol=2e-6)
     if not ok:failed.append(dict(name=name,dtype=str(x.dtype),max_abs_difference=float((x-y).abs().max()) if x.is_floating_point() else None))
    row=dict(frame=index,batch=batch,horizon=horizon,tensors=len(left),all_forward_tensors_bitwise_equal=not different,
     changed_float_tensors=different,numerical_comparison_passed=not failed,failed=failed,
     baseline_engineering_s=left_s,fused_engineering_s=right_s)
    rows.append(row);save(phase='complete_prediction_comparison',rows=rows,compile_options=compile_receipt,fixed_point_stats=fused.fixed_point_stats)
    if failed:raise RuntimeError('Full predicted states or validity differ beyond the preregistered comparison')
    if batch==16:last=(b,actions)
  steady=[]
  for repeat in range(3):
   for label,getter in [('reference',original_getter),('fused',lambda:fused)]:
    _,elapsed=predict(*last,getter);steady.append(dict(repeat=repeat,executor=label,seconds=elapsed,batch=16,horizon=5))
  assert digest()==before and compile_receipt['calls']>0
  save(phase='complete',rows=rows,steady=steady,compile_options=compile_receipt,NN_weights_unchanged=True,
   all_boolean_and_integer_predictions_bitwise_equal=True,all_complete_predictions_within_registered_roundoff_comparison=True,
   native_admission_requires_review=True,source_sha256=fused.source_sha256,fixed_point_stats=fused.fixed_point_stats)
 except BaseException as e:
  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
 finally:
  if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
if __name__=='__main__':main()
