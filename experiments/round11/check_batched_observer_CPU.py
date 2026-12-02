"""Actual B1 equivalence and independent B4 histories on public developer RGB.

This is an untimed numerical operator check; it is not a task evaluation or a
formal optimizer update and loads no prediction/final-test observations.
"""
from pathlib import Path
import importlib.util,json,os,sys,time,traceback
import numpy as np
import torch
import cv2
D=Path(__file__).resolve().parent;R=D.parent;torch.set_num_threads(1);cv2.setNumThreads(1)
state=dict(phase='construct_operator_comparison',pid=os.getpid(),GPU_jobs_started=0,executed_actions=0,optimizer_updates=0,formal_result=False)
def save(**v):
    state.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATUS.json')
def policy(name,planfile):
    plan=json.loads((D/planfile).read_text());pkg=plan['package']['path'];sys.path.insert(0,pkg)
    spec=importlib.util.spec_from_file_location(name,str(Path(pkg)/'diagnostic_policy.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module.DiagnosticPolicy(plan,device='cpu')
def sample(root,index):
    return torch.load(root/('public-observation-%03d.pt'%index),map_location='cpu',weights_only=True)
save()
try:
    baseline=policy('batch_probe_baseline','baseline-plan.json')
    candidate=policy('batch_probe_candidate','candidate-plan.json')
    root=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
    left=right=None;rows=[]
    with torch.no_grad():
        for index in range(27):
            data=sample(root,index)
            obs=baseline.PublicObservation.from_dict(data,512)
            baseline._observability.update(obs);candidate._observability.update(obs)
            left=baseline.model.observe(obs,left,initial_velocity_is_known_zero=(index==0))
            right=candidate.model.observe(obs,right,initial_velocity_is_known_zero=(index==0))
            row=dict(frame=index,position_difference_m=float((left.physical.object_position_m-right.physical.object_position_m).abs().max()),
                keypoint_difference_px=float((left.keypoint_pixels-right.keypoint_pixels).abs().max()),
                hidden_difference=float((left.hidden-right.hidden).abs().max()),
                same_geometry_valid=bool(torch.equal(left.geometry_valid,right.geometry_valid)),
                same_fresh=bool(torch.equal(left.fresh_geometry_valid,right.fresh_geometry_valid)),
                same_velocity=bool(torch.equal(left.velocity_valid,right.velocity_valid)))
            rows.append(row);save(phase='actual_B1_old_new_operator_comparison',B1_rows=rows)
        assert all(r['position_difference_m']<=1e-9 and r['keypoint_difference_px']<=1e-4 and r['hidden_difference']<=1e-6
                   and r['same_geometry_valid'] and r['same_fresh'] and r['same_velocity'] for r in rows)
        group=policy('batch_probe_B4','candidate-plan.json')
        singles=[policy('batch_probe_single_'+str(i),'candidate-plan.json') for i in range(4)]
        previous=None;single_previous=[None]*4;batch_rows=[]
        starts=[0,2,4,6]
        for step in range(8):
            parts=[sample(root,start+step) for start in starts]
            combined={key:torch.cat([part[key] for part in parts],0) for key in parts[0]}
            o=group.PublicObservation.from_dict(combined,512);group._observability.update(o)
            previous=group.model.observe(o,previous,initial_velocity_is_known_zero=(step==0))
            for row,one in enumerate(singles):
                observation=one.PublicObservation.from_dict(parts[row],512);one._observability.update(observation)
                value=one.model.observe(observation,single_previous[row],initial_velocity_is_known_zero=(step==0));single_previous[row]=value
                compare=dict(step=step,row=row,keypoint_difference_px=float((previous.keypoint_pixels[row:row+1]-value.keypoint_pixels).abs().max()),
                    position_difference_m=float((previous.physical.object_position_m[row:row+1]-value.physical.object_position_m).abs().max()),
                    same_geometry_valid=bool(torch.equal(previous.geometry_valid[row:row+1],value.geometry_valid)),
                    same_velocity_valid=bool(torch.equal(previous.velocity_valid[row:row+1],value.velocity_valid)))
                batch_rows.append(compare)
            # Explicitly invalidate only row2 in the batch and its independent
            # counterpart; neighboring tracking histories must remain intact.
            if step==3:
                group._temporal_RGB_tracker.invalidate_rows(torch.tensor([False,False,True,False]))
                singles[2]._temporal_RGB_tracker.invalidate_rows(torch.tensor([True]))
            save(phase='actual_B4_row_isolation_comparison',B1_rows=rows,B4_rows=batch_rows)
        passed=all(r['keypoint_difference_px']<=.002 and r['position_difference_m']<=1e-8 and r['same_geometry_valid'] and r['same_velocity_valid'] for r in batch_rows)
        save(phase='B1_equivalence_and_B4_row_isolation_passed' if passed else 'B4_row_isolation_rejected',
            B1_rows=rows,B4_rows=batch_rows,row_specific_anchor_invalidation_checked=True,
            maximum_B4_keypoint_difference_px=max(r['keypoint_difference_px'] for r in batch_rows),
            maximum_B4_position_difference_m=max(r['position_difference_m'] for r in batch_rows),
            actual_B4_QAT_backward_not_yet_qualified=True)
        assert passed
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
