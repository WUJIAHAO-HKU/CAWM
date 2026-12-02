"""Fixed public development inputs, full learned residual, no simulator/actions."""
from pathlib import Path
from dataclasses import fields,make_dataclass
import argparse,hashlib,json,sys,time,torch
D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182'

def save(p,v):
 q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--mode',choices=['reference','selective','cached','combined','rowwise','rowwise_selective'],required=True);parser.add_argument('--device',default='cpu');parser.add_argument('--case-count',type=int,default=6);parser.add_argument('--cases-file',default='retry_cases.pt');a,_=parser.parse_known_args()
 out=Path(a.output);out.mkdir(exist_ok=True);assert not (out/'RESULTS.json').exists() and not (out/'REPORT.json').exists(),'Preserve earlier replay results';torch.set_num_threads(1);torch.manual_seed(0)
 cfg=json.loads((F/'PROTOCOL.json').read_text());sys.path.insert(0,str(D));sys.path.insert(0,cfg['model_source']['path'])
 from full_model import restore_full_model
 from cad_needle_physics import NeedlePhysicalState
 from instance_position_early_exit_v186 import install_for_comparison
 from independent_adaptive_inference_v2 import install as adaptive
 from selective_refinement import install as selective
 from position_cache import install as cached
 from position_rowwise import install as rowwise
 cp=F/'exports/M0/USER_FROZEN_V199/checkpoint.pt';payload=torch.load(cp,map_location='cpu',weights_only=True)
 assert payload['resume']['phase_updates']==dict(grounding=0,H1=200,H5=200,H10=120)
 m=restore_full_model(payload,runtime_path=cfg['runtime']['path'],runtime_sha256=cfg['runtime']['sha256'],device=a.device,backend='tensor').eval()
 from inference_static_residual_cache_candidate import install as static_residual
 static_residual(m)
 assert sum(p.numel() for p in m.parameters())==1098888
 weights={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
 cases=torch.load(D/a.cases_file,map_location='cpu',weights_only=True)[:a.case_count]
 receipts={};rows=[]
 with torch.no_grad():
  receipts['position_reference']=install_for_comparison(m.physics)
  if a.mode in ['cached','combined']:receipts['position_cache']=cached(m.physics)
  if a.mode in ['rowwise','rowwise_selective']:receipts['rowwise']=rowwise(m.physics)
  if a.mode in ['selective','combined','rowwise_selective']:receipts['selective']=selective(m.physics,.002)
  else:receipts['adaptive']=adaptive(m.physics,.002)
  stage_events=[]
  original_reference=m.physics._adaptive_numerical_reference_step
  def timed_reference(self,*args,**kwargs):
   begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
   label=self.integration_policy['near_substep_s'];begin.record()
   result=original_reference(self,*args,**kwargs);end.record();stage_events.append((label,begin,end))
   return result
  m.physics._adaptive_numerical_reference_step=timed_reference
  for case in cases:
   batch=len(case['actions']);physical={k:(v.to(a.device).repeat_interleave(batch,0) if len(v)==1 else v.to(a.device)) for k,v in case['physical'].items()};assert all(len(v)==batch for v in physical.values())
   base_fields={f.name for f in fields(NeedlePhysicalState)}
   extras=[(k,torch.Tensor,None) for k in physical if k not in base_fields]
   State=make_dataclass('PublicCapturedState',extras,bases=(NeedlePhysicalState,)) if extras else NeedlePhysicalState
   state=State(**physical);action=case['actions'].to(a.device);hidden=case['hidden'].to(a.device).expand(batch,-1);nodes=case['nodes'].to(a.device).expand(batch,-1,-1)
   h=m.imagination(torch.cat((hidden,nodes[:,0],action),-1),hidden);context=torch.cat((h,nodes[:,0]),-1)
   def callback(live,dt):return m.predict_control_residual(context,action,live,dt)
   save(out/'status.json',dict(phase='physical_transition',case=case['id'],mode=a.mode,pid=__import__('os').getpid(),epoch=time.time()))
   if a.device.startswith('cuda'):torch.cuda.synchronize()
   started=time.perf_counter();result,used=m.physics.step(state,action,callback)
   if a.device.startswith('cuda'):torch.cuda.synchronize()
   elapsed=time.perf_counter()-started
   row=dict(case=case['id'],batch=batch,seconds=elapsed,source=case['source'],source_sha256=case['source_sha256'],
       output={f.name:getattr(result,f.name).detach().cpu().tolist() if torch.is_tensor(getattr(result,f.name)) else getattr(result,f.name) for f in fields(result)},
       used_impulses=used.detach().cpu().tolist(),feasible=m.physics.last_physics_feasible.detach().cpu().tolist(),
       adaptive=dict(m.physics._adaptive_numerical_stats))
   row['CUDA_event_transition_stages_ms']=[dict(near_substep_s=label,ms=begin.elapsed_time(end)) for label,begin,end in stage_events]
   stage_events.clear()
   rows.append(row);save(out/'RESULTS.json',rows)
   print(json.dumps(dict(mode=a.mode,case=case['id'],seconds=elapsed,feasible=row['feasible'],retries=row['adaptive']['retries'])),flush=True)
 unchanged=all(torch.equal(v,m.state_dict()[k].detach().cpu()) for k,v in weights.items());assert unchanged
 report=dict(mode=a.mode,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),logical_parameters=1098888,weights_unchanged=unchanged,
     cases=len(rows),actual_optimizer_updates=0,device=a.device,CUDA_initialized=torch.cuda.is_initialized(),
     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     scope='Complete contact transition including actual full520 NN residual on fixed public development inputs; A100 tensor backend; not native whole-MPPI latency',
     peak_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None)
 save(out/'REPORT.json',report);save(out/'status.json',dict(phase='complete',**report))
if __name__=='__main__':main()
