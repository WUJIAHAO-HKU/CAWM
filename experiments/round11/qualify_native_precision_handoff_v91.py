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
def finalize_pipeline():
 signal.alarm(0)
 proof=D/'NATIVE_NUMERICAL_PROOF.json'
 proof.write_text(json.dumps(state,indent=2)+'\n')
 try:
  bindings={'finalize_precision_pipeline_v90.py': '3e98f5060bb586f73bc4f016da0e19f89345a0dbf570bce0c3070eb9c8289d2f', 'qualified_fused_executor_v90.py': 'befa8ec145f8104434ea85d13fda8069566cf321a94cd23a801e37e4ee826ba0', 'fused_tiny_qp_candidate_v76.py': 'cc1764e1d657421d602d7c6a1407edde619868fcdd77ccb50d466d5b583ccf61'}
  for name,digest in bindings.items():
   if hashlib.sha256((S/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Prepared finalizer/source changed:'+name)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  result=subprocess.run([sys.executable,str(S/'finalize_precision_pipeline_v90.py'),'--proof',str(proof)],
   env=env,cwd=str(S),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=350)
  (D/'precision-handoff.log').write_text(result.stdout)
  if result.returncode:raise RuntimeError('Precision handoff failed:'+result.stdout[-4000:])
  save(pipeline_activation=json.loads(result.stdout),native_numerical_proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())
 except Exception as error:
  value=dict(epoch=time.time(),error=repr(error),traceback=traceback.format_exc(),numeric_proof_preserved=str(proof),formal_SR=None)
  (D/'POST_PROOF_ACTIVATION_ERROR.json').write_text(json.dumps(value,indent=2)+'\n')
  save(pipeline_activation_error=value)

def main():
 lease=None
 try:
  tool=D/'SYSTEM_COMPILER.json'
  receipt=json.loads(tool.read_text());assert receipt['C_shared_library_smoke'] and receipt['CPP17_shared_library_smoke']
  os.environ.pop('TORCH_COMPILE_DISABLE',None)
  os.environ.update(CC=receipt['CC'],CXX=receipt['CXX'],CUDA_VISIBLE_DEVICES='0',
   TORCHINDUCTOR_CACHE_DIR=str(D/'inductor-cache'),TRITON_CACHE_DIR=str(D/'triton-cache'),
   TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  signal.signal(signal.SIGALRM,timeout);signal.alarm(6*86400)
  until=time.time()+6*86400
  while not (D/'A100_PROOF_COMPLETE.json').exists():
   save(phase='waiting_complete_A100_numerical_and_speed_proof_before_GPU');time.sleep(20)
   if time.time()>=until:raise TimeoutError('A100 prerequisite proof did not complete')
  prerequisite=json.loads((D/'A100_PROOF_COMPLETE.json').read_text())
  proof=json.loads((D/'A100_STATUS_PROOF.json').read_text())
  assert hashlib.sha256((D/'A100_STATUS_PROOF.json').read_bytes()).hexdigest()==prerequisite['sha256']
  assert proof['phase']=='complete' and len(proof['rows'])==10
  assert all(r['all_forward_tensors_bitwise_equal'] for r in proof['rows'])
  assert proof['source_sha256']==hashlib.sha256((D/'fused_tiny_qp_candidate_v76.py').read_bytes()).hexdigest()
  if prerequisite['steady_speedup']<1.2:
   save(phase='native_GPU_check_cancelled_no_reliable_A100_gain',A100_speedup=prerequisite['steady_speedup']);return
  lease=Path('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock').open('a+')
  save(phase='waiting_native_shared_GPU_lease_after_complete_A100_proof',A100_speedup=prerequisite['steady_speedup'])
  fcntl.flock(lease,fcntl.LOCK_EX);signal.alarm(2400)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  until=time.time()+120
  while True:
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
   if not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):break
   if time.time()>=until:raise RuntimeError('Native GPU remains occupied despite the acquired shared lease')
   time.sleep(5)
  import torch
  torch.set_num_threads(1)
  import torch._dynamo.config
  assert torch._dynamo.config.disable is False,'A nonempty TORCH_COMPILE_DISABLE string disables compilation'
  from fused_tiny_qp_candidate_v76 import FusedTinyQPContact,disable_triton_fp_fusion
  from qualify_deferred_residual_v57 import tensors
  compile_receipt=disable_triton_fp_fusion()
  save(phase='private_Triton_compile_smoke',toolchain=dict(path=str(tool),sha256=hashlib.sha256(tool.read_bytes()).hexdigest()),
   GPU=torch.cuda.get_device_name(),other_GPU_work=apps,CPU_quota_cores=2,torch=str(torch.__version__))
  @torch.compile(fullgraph=True,dynamic=False,options={'compile_threads':1,'triton.cudagraphs':False})
  def smoke(x):return x*1.25+x.square()
  x=torch.linspace(-1,1,64,device='cuda:0');assert torch.allclose(smoke(x),x*1.25+x.square(),rtol=0,atol=1e-7)
  assert compile_receipt['calls']>0
  plan=json.loads((S/'jobs/M0-static-clearance-v68-development-H10/plan.json').read_text())
  sys.path.insert(0,plan['development_source']['path'])
  from diagnostic_policy import DiagnosticPolicy
  package=DiagnosticPolicy(plan,device='cuda:0');model=package.model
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
  nominal=json.loads((D/'NOMINAL_PLAN_FIXTURES.json').read_text())['rows']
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
    import dataclasses
    scoring_module=next(sys.modules[cls.__module__] for cls in type(package.planner).__mro__
     if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
    budget=dataclasses.replace(package.planner.budget,horizon=horizon,candidates=batch)
    for key in ['declared_tool_static_validity','declared_tool_static_clearance_m']:
     left['.'+key]=getattr(baseline,key).detach().cpu();right['.'+key]=getattr(candidate,key).detach().cpu()
    ls,lv=scoring_module.trajectory_scores(baseline,budget);rs,rv=scoring_module.trajectory_scores(candidate,budget)
    left['.actual_MPPI_scores']=ls.detach().cpu();right['.actual_MPPI_scores']=rs.detach().cpu()
    left['.actual_MPPI_validity']=lv.detach().cpu();right['.actual_MPPI_validity']=rv.detach().cpu()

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
    rows.append(row);save(phase='complete_prediction_comparison',rows=rows,compile_options=compile_receipt)
    if failed:raise RuntimeError('Full predicted states or validity differ beyond the preregistered comparison')
    if batch==16:last=(b,actions)
  steady=[]
  for repeat in range(3):
   for label,getter in [('reference',original_getter),('fused',lambda:fused)]:
    _,elapsed=predict(*last,getter);steady.append(dict(repeat=repeat,executor=label,seconds=elapsed,batch=16,horizon=5))
  assert digest()==before and compile_receipt['calls']>0
  save(phase='complete',rows=rows,steady=steady,compile_options=compile_receipt,NN_weights_unchanged=True,
   all_boolean_and_integer_predictions_bitwise_equal=True,all_complete_predictions_within_registered_roundoff_comparison=True,
   native_admission_requires_review=True,source_sha256=fused.source_sha256)
  finalize_pipeline()
 except BaseException as e:
  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc())
  # A failed optimization cannot stall the already-qualified precision score: retain the original complete executor.
  finalize_pipeline();raise
 finally:
  if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
if __name__=='__main__':main()
