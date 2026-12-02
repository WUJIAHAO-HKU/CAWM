"""Screen fused original tiny-QPs with the real recurrent CUDA-graph VJP adapter.

This produces numerical engineering evidence only. It never commits an
optimizer update or changes the live registered QAT worker/backend.
"""
from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback

D=Path(__file__).resolve().parent
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
state=dict(pid=os.getpid(),formal_SR=None,actual_optimizer_updates=0,training_admitted=False,
 scope='Micro-VJP and recurrent-buffer engineering qualification; actual full-model QAT remains unchanged')
def save(**values):
 state.update(values,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(D/'STATUS.json')
def timeout(signum,frame):raise TimeoutError('Bounded training-VJP qualification exceeded1800s')
def main():
 lease=None
 try:
  tool=json.loads(Path('/opt/qawm-contact/tools/private-native-compiler-v75/READY.json').read_text())
  os.environ.pop('TORCH_COMPILE_DISABLE',None)
  os.environ.update(CC=tool['CC'],CXX=tool['CXX'],CUDA_VISIBLE_DEVICES='0',
   TORCHINDUCTOR_CACHE_DIR=str(D/'inductor-cache'),TRITON_CACHE_DIR=str(D/'triton-cache'),
   TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  lease=Path('/opt/qawm-contact/leases/gpu0.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  assert not any(x.split(',')[0].strip()==uuid for x in apps.splitlines()),'GPU0 is occupied'
  signal.signal(signal.SIGALRM,timeout);signal.alarm(1800)
  import torch
  torch.set_num_threads(1)
  from fused_tiny_qp_candidate_v76 import FusedTinyQPContact,clone_function,disable_triton_fp_fusion
  compile_receipt=disable_triton_fp_fusion()
  plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
  sys.path.insert(0,plan['development_source']['path'])
  sys.path.insert(0,'/opt/qawm-contact/round11/canonical-runtime-v44-multi-model')
  from diagnostic_policy import DiagnosticPolicy
  from raw_graph_ad import CanonicalGraphAD
  package=DiagnosticPolicy(plan,device='cuda:0');model=package.model
  assert sum(p.numel() for p in model.parameters())==1098888 and int(model.world_optimizer_steps)==620
  original_getter=model.physics._mathematical_core;original=original_getter()
  raw=getattr(original,'reference',getattr(original,'function',None));assert callable(raw)
  candidate=FusedTinyQPContact(raw);compiled=clone_function(raw,candidate.compiled_functions)
  source=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101'
  fixtures=json.loads((S/'deferred-sync-A100-v67/NOMINAL_PLAN_FIXTURES.json').read_text())['rows']
  def digest():
   h=hashlib.sha256()
   for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
   return h.hexdigest()
  before=digest();belief=None;rows=[];captured={};adapters={};sync=lambda:torch.cuda.synchronize()
  save(phase='replay_full_causal_visual_history',GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),
   NN_weights_sha256=before,checkpoint=plan['checkpoint'],selected_GPU_idle_preflight=True,other_GPU_apps=apps)
  used=[0,1,2,3,9]
  def leaves(args):return tuple(v.detach().contiguous().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point() else v for v in args)
  def objective(outputs):
   total=outputs[0].sum()*0
   for index in used:
    v=outputs[index];scale=2*model.physics.cfg.cube_half_side_m if index==1 else 1/model.physics.cfg.mass_kg if index in [2,3,9] else 1.
    weights=torch.linspace(.25,1.,v.numel(),device=v.device,dtype=v.dtype).reshape(v.shape)
    total=total+(v*weights).sum()*scale
   return total
  def evaluate(adapter,args,*,recurrent=False):
   left=leaves(args);inputs=[v for v in left if torch.is_tensor(v) and v.requires_grad]
   sync();start=time.perf_counter();outputs=adapter(*left);loss=objective(outputs)
   if recurrent:
    angle=torch.tensor(.003,device='cuda:0');cs=angle.cos();sn=angle.sin()
    rotation=torch.stack((cs,-sn,cs*0,sn,cs,cs*0,cs*0,cs*0,cs*0+1)).reshape(3,3)
    changed=list(args)
    for j in [1,2,3,4,5,6,8]:changed[j]=args[j].detach()@rotation.T
    changed[4]=changed[4]+changed[4].new_tensor([3e-6,-2e-6,1e-7])
    second=leaves(tuple(changed));second_inputs=[v for v in second if torch.is_tensor(v) and v.requires_grad]
    assert any(not torch.equal(x,y) for x,y in zip(left,second) if torch.is_tensor(x))
    second_outputs=adapter(*second);loss=loss+.37*objective(second_outputs);inputs=inputs+second_inputs
   grad=torch.autograd.grad(loss,inputs,allow_unused=True)
   sync();elapsed=time.perf_counter()-start
   gradients=[torch.zeros_like(x) if g is None else g for x,g in zip(inputs,grad)]
   output_values=tuple(outputs)+tuple(second_outputs) if recurrent else tuple(outputs)
   return [v.detach().clone() for v in output_values],gradients,elapsed
  for frame in range(46):
   observation=torch.load(source/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True)
   obs=package.PublicObservation.from_dict({k:v.to('cuda:0') for k,v in observation.items()},model.cfg.image_size)
   package._observability.update(obs)
   with torch.no_grad():belief=model.observe(obs,belief,initial_velocity_is_known_zero=frame==0)
   if frame not in [0,45]:continue
   sequence=torch.tensor(fixtures[str(frame)]['sequence'],device='cuda:0').float()[:1]
   actions=sequence[None].repeat(4,1,1);captured.clear()
   def collect(*args):
    if 'args' not in captured:captured['args']=tuple(v.detach().clone() if torch.is_tensor(v) else v for v in args)
    return original(*args)
   model.physics._mathematical_core=lambda:collect
   with torch.no_grad():model.imagine(belief.repeat_interleave(4),actions)
   model.physics._mathematical_core=original_getter;args=captured['args'];dt=args[-1]
   key=float(dt)
   if key not in adapters:adapters[key]=(CanonicalGraphAD(raw,dt),CanonicalGraphAD(compiled,dt))
   reference,fused=adapters[key]
   for recurrent in [False,True]:
    save(phase='eager_oracle_recurrent_VJP',frame=frame,recurrent=recurrent,rows=rows)
    oracle,go,to=evaluate(raw,args,recurrent=recurrent)
    save(phase='reference_recurrent_VJP',frame=frame,recurrent=recurrent,rows=rows)
    a,ga,ta=evaluate(reference,args,recurrent=recurrent)
    save(phase='compile_or_run_fused_recurrent_VJP',frame=frame,recurrent=recurrent,rows=rows)
    b,gb,tb=evaluate(fused,args,recurrent=recurrent)
    checks=[]
    for index,(x,y,z) in enumerate(zip(ga,gb,go)):
     finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(z).all())
     checks.append(dict(input=index,finite=finite,bitwise_equal=torch.equal(x,y),
      reference_matches_eager_oracle=finite and bool(torch.allclose(x,z,rtol=2e-3,atol=2e-5)),
      fused_matches_eager_oracle=finite and bool(torch.allclose(y,z,rtol=2e-3,atol=2e-5)),
      comparison_passed=finite and bool(torch.allclose(x,y,rtol=2e-3,atol=2e-5)) and bool(torch.allclose(x,z,rtol=2e-3,atol=2e-5)) and bool(torch.allclose(y,z,rtol=2e-3,atol=2e-5)),
      max_absolute_difference=float((x-y).abs().max()),reference_max_abs=float(x.abs().max())))
    forward=all(torch.equal(x,y) and torch.equal(x,z) for x,y,z in zip(a,b,oracle))
    row=dict(frame=frame,batch=4,physical_microstep_s=dt,two_forward_calls_before_backward=recurrent,
     forward_bitwise_equal=forward,gradient_checks=checks,all_VJP_comparisons_passed=all(v['comparison_passed'] for v in checks),
     distinct_input_values_for_recurrent_case=recurrent,forward_output_tensors_compared=len(a),eager_oracle_engineering_seconds=to,
     reference_engineering_seconds=ta,fused_engineering_seconds=tb)
    rows.append(row);save(phase='recurrent_VJP_compared',rows=rows,compile_options=compile_receipt)
    if not forward or not row['all_VJP_comparisons_passed']:raise RuntimeError('Actual original core/VJP comparison failed')
  assert digest()==before and len(rows)==4
  save(phase='micro_VJP_screen_complete',rows=rows,NN_weights_unchanged=True,compile_options=compile_receipt,
   full_H1_H5_H10_neural_parameter_gradient_comparison_still_required=True,training_admitted=False)
 except BaseException as e:
  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
 finally:
  if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
if __name__=='__main__':main()
