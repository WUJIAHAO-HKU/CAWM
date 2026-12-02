"""Fresh-process, matched full-MPPI replay; no simulator or executed actions."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
D=Path(__file__).resolve().parent
S=D.parent
J=S/'jobs/M0-rigid-position-v186-development-H1'
E=J/'seed2026112101'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['reference','candidate'],required=True);a=p.parse_args()
 out=D/a.mode;out.mkdir(exist_ok=False)
 proof=json.loads((D/'H10_GPU_R4_COMPARISON.json').read_text());assert proof['all_passed']
 original_plan=json.loads((J/'plan.json').read_text());plan=dict(original_plan)
 plan['executor_agreement_receipt']=str(out/'original-reference-first-plan.json')
 sys.path.insert(0,plan['package']['path'])
 from diagnostic_policy import DiagnosticPolicy,verify_source
 verify_source(plan['package'])
 import torch
 torch.set_num_threads(1);torch.manual_seed(193)
 started=time.time();policy=DiagnosticPolicy(plan,device='cuda:0');policy.reset(2026112101)
 weights_before={k:v.detach().cpu().clone() for k,v in policy.model.state_dict().items() if torch.is_tensor(v)}
 modification=None
 if a.mode=='candidate':
  sys.path.insert(0,str(D))
  from instance_position_graph import install_for_comparison
  modification=install_for_comparison(policy.model.physics)
  # Prefix pruning can expose every active batch size from1 through16.
  # This changes only the bounded capture-cache capacity, not a tensor op.
  policy.model.physics.position_graph_comparison_handle.graph.max_shapes=32
  modification['maximum_capture_signatures']=32
 frames=[0,30,62];rows=[];bindings={}
 with torch.no_grad():
  for frame in range(max(frames)+1):
   path=E/('public-observation-%03d.pt'%frame);bindings[path.name]=sha(path)
   raw=torch.load(path,map_location='cpu',weights_only=True)
   raw={k:v.to('cuda:0') for k,v in raw.items()}
   if frame not in frames:
    o=policy.PublicObservation.from_dict(raw,policy.model.cfg.image_size)
    policy._observability.update(o)
    policy.belief=policy.model.observe(o,policy.belief,initial_velocity_is_known_zero=False)
    continue
   # Each query uses the same reset sampler/warm-state convention in both
   # processes. This is a qualification input, not a re-execution of the task.
   policy.planner.reset();policy.generator.manual_seed(2026112101+frame)
   save(out/'status.json',dict(phase='planning',frame=frame,pid=os.getpid(),epoch=time.time()))
   action,record=policy.act(raw)
   rows.append(dict(frame=frame,action=action.detach().cpu().tolist(),record=record))
   save(out/'calls.json',rows)
 unchanged=all(torch.equal(v,policy.model.state_dict()[k].detach().cpu()) for k,v in weights_before.items())
 assert unchanged,'Replay changed model tensors'
 result=dict(mode=a.mode,phase='complete',pid=os.getpid(),started_epoch=started,ended_epoch=time.time(),
  GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),checkpoint=plan['checkpoint'],
  package=plan['package'],original_plan_sha256=sha(J/'plan.json'),source_sha256=sha(__file__),
  input_bindings=bindings,frames=frames,scope='Matched recorded visual histories; reset MPPI sampler per selected frame; first call includes original-reference comparison',
  neural_state_unchanged=unchanged,executed_actions=0,optimizer_updates=0,Isaac_started=False,
  formal_SR=None,standalone_paper_latency=False,modification=modification,
  peak_allocated_bytes=torch.cuda.max_memory_allocated(),calls=rows)
 save(out/'result.json',result);save(out/'status.json',dict(phase='complete',pid=os.getpid(),epoch=time.time()))
 print(json.dumps(dict(mode=a.mode,completed_frames=frames,weights_unchanged=unchanged)),flush=True)
if __name__=='__main__':main()
