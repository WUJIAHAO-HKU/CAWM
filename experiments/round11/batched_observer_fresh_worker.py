"""One complete observer package per process for causal numerical checks."""
from pathlib import Path
import argparse,importlib.util,json,os,sys,time,traceback
import torch,cv2
torch.set_num_threads(1);cv2.setNumThreads(1)
D=Path(__file__).resolve().parent;R=D.parent
p=argparse.ArgumentParser();p.add_argument('--case',required=True);a=p.parse_args()
case=a.case;out=D/case;out.mkdir(exist_ok=False)
state=dict(phase='construct_one_actual_package',pid=os.getpid(),case=case,GPU_jobs_started=0,optimizer_updates=0,executed_actions=0)
def save(**v):
 state.update(v,epoch=time.time());q=out/'STATUS.pending';q.write_text(json.dumps(state,indent=2));q.replace(out/'STATUS.json')
save()
try:
 plan=json.loads((D/('baseline-plan.json' if case=='baseline_B1' else 'candidate-plan.json')).read_text())
 pkg=Path(plan['package']['path']);sys.path.insert(0,str(pkg))
 spec=importlib.util.spec_from_file_location('single_package_policy',pkg/'diagnostic_policy.py')
 module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 policy=module.DiagnosticPolicy(plan,device='cpu')
 root=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
 row_index=int(case[-1]) if case.startswith('single_row') else None
 starts=[0,16,2,16]
 count=27 if case in ['baseline_B1','candidate_B1'] else 11
 previous=None;records=[]
 with torch.no_grad():
  for step in range(count):
   if case in ['baseline_B1','candidate_B1']:indices=[step]
   elif case=='candidate_B4':indices=[s+step for s in starts]
   else:indices=[starts[row_index]+step]
   parts=[torch.load(root/('public-observation-%03d.pt'%i),map_location='cpu',weights_only=True) for i in indices]
   raw={k:torch.cat([v[k] for v in parts],0) for k in parts[0]}
   o=policy.PublicObservation.from_dict(raw,512);policy._observability.update(o)
   known_stationary=bool(case in ['baseline_B1','candidate_B1'] and step==0)
   previous=policy.model.observe(o,previous,initial_velocity_is_known_zero=known_stationary)
   records.append(dict(frame_indices=indices,keypoints=previous.keypoint_pixels.clone(),position=previous.physical.object_position_m.clone(),
       hidden=previous.hidden.clone(),geometry_valid=previous.geometry_valid.clone(),fresh=previous.fresh_geometry_valid.clone(),
       velocity_valid=previous.velocity_valid.clone(),
       rejected=torch.tensor(policy._contact_RGB_observer['records'][-1]['rejected_current_RGB_pose'],dtype=torch.bool)))
   if step==3 and case=='candidate_B4':
    policy._temporal_RGB_tracker.invalidate_rows(torch.tensor([False,False,True,False]))
   elif step==3 and case=='single_row2':
    policy._temporal_RGB_tracker.invalidate_rows(torch.tensor([True]))
   save(phase='actual_causal_observation_history',completed_frames=len(records),last_indices=indices)
 torch.save(records,out/'OUTPUTS.pt')
 save(phase='complete_one_fresh_observer_package',completed_frames=len(records),neural_parameters=policy.parameter_inventory['logical_parameters'])
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
