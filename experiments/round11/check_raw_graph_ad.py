"""Isolated multi-use AD equivalence gate for the unchanged contact kernel."""
import fcntl,json,os,sys,time,traceback
from pathlib import Path
import subprocess

R=Path(__file__).resolve().parent.parent
out=R/'canonical-graph-AD-check-v1';out.mkdir(exist_ok=False)
def save(**value):
    value.update(PID=os.getpid(),epoch=time.time(),formal_optimizer_updates=0)
    p=out/'status.tmp';p.write_text(json.dumps(value,indent=2));p.replace(out/'status.json')
save(phase='queued')
plan=json.loads((R/'task2-k16-plan.json').read_text())
try:
 with Path(plan['native_queue_lock']).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():time.sleep(2)
  import torch
  torch.set_num_threads(2)
  sys.path[:0]=[plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
  from full_model import restore_full_model
  from contact_math_kernel import make_contact_kernel
  from raw_graph_ad import CanonicalGraphAD
  payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
  model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor')
  c=model.physics.cfg;half=c.cube_half_side_m;device='cuda:0';B=4
  corners=torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)],device=device)*half
  lever=torch.cat((torch.tensor([[-half,0,0],[half,0,0]],device=device),corners))[None].repeat(B,1,1)
  gap=torch.cat((torch.full((B,2),100e-6,device=device),corners[None,:,2].expand(B,-1)+half),1)
  normal=torch.tensor([[[1.,0,0],[-1.,0,0]]+[[0.,0,1.]]*8],device=device).repeat(B,1,1)
  boundary=torch.zeros(B,10,3,device=device);velocity=torch.zeros(B,3,device=device);velocity[:,2]=-1e-4
  omega=torch.zeros_like(velocity);tips=lever[:,:2]+torch.tensor([[[0.,0,half]]],device=device)
  aperture=torch.full((B,1),max(1e-6,2*half-c.finger_command_tip_offset_m-1e-6),device=device)
  attraction=torch.zeros(B,10,3,device=device)
  raw=make_contact_kernel(c);dt=.0005;records=[]
  for contact in (False,True):
   g=gap.clone()
   if contact:g[:,:2]=0
   source=(g,normal,lever,boundary,velocity,omega,tips,aperture,attraction)
   def leaves():return tuple(v.detach().clone().requires_grad_(True) for v in source)
   left,right=leaves(),leaves();graph=CanonicalGraphAD(raw,dt)
   def chain(function,values):
    current=values;outputs=[]
    for step in range(3):
     result=function(*current,dt);outputs.append(result)
     current=(*current[:4],result[0]+values[4]*.01,result[1],*current[6:])
    objective=sum(v[0].sum()+v[1].sum()*(2*half)+(v[2].sum()+v[3].sum())/c.mass_kg for v in outputs)
    return outputs,objective
   save(phase='three_recurrent_calls_forward_backward',fingers_active=contact)
   torch.cuda.synchronize();t=time.perf_counter();a,la=chain(raw,left);ga=torch.autograd.grad(la,left,allow_unused=True);torch.cuda.synchronize();reference_s=time.perf_counter()-t
   torch.cuda.synchronize();t=time.perf_counter();b,lb=chain(graph,right);gb=torch.autograd.grad(lb,right,allow_unused=True);torch.cuda.synchronize();graph_s=time.perf_counter()-t
   forward=all(torch.equal(x,y) for aa,bb in zip(a,b) for x,y in zip(aa,bb));derivative=True;errors=[]
   for x,y,ix,iy in zip(ga,gb,left,right):
    x=torch.zeros_like(ix) if x is None else x;y=torch.zeros_like(iy) if y is None else y
    derivative=derivative and bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x,y,rtol=2e-3,atol=2e-5))
    errors.append(float((x-y).abs().max()))
   records.append(dict(fingers_active=contact,recurrent_uses=3,forward_identical=forward,VJP_equal=derivative,
    VJP_maximum_error_by_input=errors,reference_s=reference_s,first_graph_s_including_capture=graph_s))
   if not (forward and derivative):raise RuntimeError('Recurrent canonical graph comparison failed:'+json.dumps(records[-1]))
  save(phase='complete',cases=records,scope='Isolated mathematical-kernel fixtures; not full-model speed or task success',GPU=torch.cuda.get_device_name(0))
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
