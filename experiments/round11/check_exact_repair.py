"""Independent CPU floor-contact checks; no task success or GPU timing claim."""
from pathlib import Path
import json,os,sys,time
os.environ['CUDA_VISIBLE_DEVICES']=''
B=Path('/opt/qawm-contact')
sys.path[:0]=[str(B/'round8/full-joint-neural-release-v10-world-prior'),str(B/'source-v4-kernel5'),str(B/'round5/integrated-release-v6')]
import torch
torch.set_num_threads(1)
from full_model import restore_full_model
from exact_repair_exit import make_exact_repair
from coupled_repair import make_repair_kernel
from contact_math_kernel import make_contact_kernel
p=torch.load(B/'round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10/checkpoint.pt',map_location='cpu',weights_only=True)
m=restore_full_model(p,runtime_path=str(B/'round5/integrated-release-v6'),runtime_sha256='71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',device='cpu',backend='tensor')
c=m.physics.cfg;half=c.cube_half_side_m
corners=torch.tensor([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])*half
lever=torch.cat((torch.tensor([[-half,0,0],[half,0,0]]),corners))[None]
gap=torch.cat((torch.full((1,2),100e-6),corners[None,:,2]+half),1)
normal=torch.tensor([[[1.,0,0],[-1.,0,0]]+[[0.,0,1.]]*8])
boundary=torch.zeros(1,10,3);initial=torch.tensor([[0.,0.,-1e-4]]);omega=torch.zeros(1,3)
tips=torch.tensor([[[-half-100e-6,0,half],[half+100e-6,0,half]]])
aperture=torch.tensor([[250e-6]]);attraction=torch.zeros(1,10,3);dt=.0005
rows=[]
with torch.no_grad():
 for fingers_active in (False,True):
  if fingers_active:
   gap[:,:2]=0
   tips=lever[:,:2].clone()
   aperture=torch.tensor([[max(1e-6,2*half-c.finger_command_tip_offset_m-1e-6)]])
  out=make_contact_kernel(c)(gap,normal,lever,boundary,initial,omega,tips,aperture,attraction,dt)
  for speed in (0.,-1e-6,-1e-5):
   velocity=out[0].clone();velocity[:,2]+=speed
   args=(gap,normal,lever,boundary,initial,omega,velocity,out[1],out[2],out[3],out[9],out[4],attraction,dt)
   start=time.perf_counter();reference=make_repair_kernel(c)(*args);slow=time.perf_counter()-start
   start=time.perf_counter();fast=make_exact_repair(c)(*args);quick=time.perf_counter()-start
   equal=all(torch.equal(a,b) for a,b in zip(reference,fast))
   rows.append(dict(fingers_active=fingers_active,extra_downward_velocity=speed,outputs_identical=equal,
                    reference_s=slow,identity_exit_s=quick,feasible=fast[4].tolist(),iterations=fast[-1].tolist()))
   if not equal:raise RuntimeError('Repair test changed output')
report=dict(scope='CPU numerical solver fixtures; not complete policy latency or native task success',cases=rows)
(B/'round11/exact-repair-CPU-check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

# Check the VJP of every physical output consumed by the residual/state chain.
# None and exact-zero gradients represent the same unused mathematical input.
gradient_rows=[]
for perturbation in (0.,-1e-6,-1e-5):
 with torch.no_grad():
  velocity=out[0].clone();velocity[:,2]+=perturbation
  items=(gap,normal,lever,boundary,initial,omega,velocity,out[1],out[2],out[3],out[9],out[4],attraction,dt)
 def leaves():
  return tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point()
               else v.detach().clone() if torch.is_tensor(v) else v for v in items)
 left,right=leaves(),leaves()
 reference=make_repair_kernel(c)(*left);fast=make_exact_repair(c)(*right)
 def objective(values):return values[0].sum()+values[1].sum()*(2*half)+(values[2].sum()+values[3].sum())/c.mass_kg
 a=[v for v in left if torch.is_tensor(v) and v.requires_grad]
 b=[v for v in right if torch.is_tensor(v) and v.requires_grad]
 ga=torch.autograd.grad(objective(reference),a,allow_unused=True)
 gb=torch.autograd.grad(objective(fast),b,allow_unused=True)
 equal=True;nonzero=0
 for va,vb,ia,ib in zip(ga,gb,a,b):
  va=torch.zeros_like(ia) if va is None else va
  vb=torch.zeros_like(ib) if vb is None else vb
  equal=equal and bool(torch.isfinite(va).all() and torch.isfinite(vb).all() and torch.allclose(va,vb,rtol=2e-3,atol=2e-5))
  nonzero+=int(bool((va!=0).any()))
 gradient_rows.append(dict(extra_downward_velocity=perturbation,VJP_equal=equal,nonzero_input_VJPs=nonzero))
 if not equal:raise RuntimeError('Repair VJP differs')
report['gradient_cases']=gradient_rows
(B/'round11/exact-repair-CPU-check.json').write_text(json.dumps(report,indent=2));print(json.dumps(gradient_rows))
