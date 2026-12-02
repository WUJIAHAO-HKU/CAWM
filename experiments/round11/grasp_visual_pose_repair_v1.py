"""Auxiliary RGB-only grasp-pose updates on an existing TRAIN episode.

The complete neural architecture is kept. These are separately counted visual
updates, not full joint/world updates and not an ablation or formal result.
The main M0/A2 GPU training remains active in parallel.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,hashlib,traceback,random
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;G=D.parent;S=G.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
p=G/'measurement-pose-tolerance20-probe.json';plan['measurement_pose_tolerance_contract']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sys.path[:0]=[str(G),plan['package']['path']]
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='Auxiliary current-RGB TRAIN fitting repair, full NN retained; not world/joint training or SR',updates=[],actual_visual_optimizer_updates=0,
    extra_collection=0,episode=202611030002,protected_test_used=False,parent_checkpoint=plan['checkpoint'])
def save(phase,**kw):
    for name,value in [('status.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),actual_visual_optimizer_updates=report['actual_visual_optimizer_updates'],**kw)),('report.json',report)]:
        p=D/name;q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
try:
    save('loading_current_visual_grasp_references')
    raw=torch.load(G.parent/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
    fit=torch.load(G/'one-train-RGB-fit-labels.pt',map_location='cpu',weights_only=True)
    labels=dict(keypoints_xy_px=torch.stack((fit['com_projection_px'],fit['marker_projection_px']),2),
        keypoints_visible=torch.stack((fit['com_projection_visible'],fit['marker_reference_valid']),2))
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model;model.physics.compile_geometry=False;model.physics._geometry_core=None
    from grasp_current_visual_losses import current_visual_losses
    names=list(model.named_parameters());report['parameters']=sum(p.numel() for _,p in names)
    initial={n:p.detach().clone() for n,p in names}
    for _,p in names:p.requires_grad_(True)
    visual=[p for n,p in names if n.startswith(('vision.','orientation_head.','visibility_head.','node_roi_project.','edge_roi_project.'))]
    other=[p for n,p in names if not n.startswith(('vision.','orientation_head.','visibility_head.','node_roi_project.','edge_roi_project.'))]
    optimizer=torch.optim.AdamW([dict(params=visual,lr=1e-4),dict(params=other,lr=1e-4)],weight_decay=1e-4)
    frames=[12,14,16,18,20,22,24,10];torch.manual_seed(0)
    report['recipe']=dict(updates=48,causal_history=4,frames=frames,learning_rate=1e-4,corner_weight=.01*512**2,
        role='Current-image correction for rejected contact windows; original full joint training continues separately')
    for step in range(48):
        frame=frames[step%len(frames)];model.train();policy._temporal_RGB_tracker.anchor=None;previous=None
        optimizer.zero_grad(set_to_none=True);losses=[];stats=[]
        save('visual_auxiliary_forward',step=step,frame=frame)
        for t in range(frame-3,frame+1):
            o=policy.PublicObservation.from_dict({k:v[t:t+1] for k,v in raw['observations'].items()},512)
            # A current-image auxiliary has no imagined/future branch. All
            # CNN/ROI/GRU/graph/orientation modules in this branch are trained.
            belief=model._observe_rgb(o,previous,initial_velocity_is_known_zero=False)
            terms,counts=current_visual_losses(model,belief,o,labels,fit,t)
            loss=terms['heatmap']+terms['coordinate']+terms['visibility']+.01*512**2*terms['current_corners']+terms['raw_neural_CAD_nonpenetration']+.01*terms['current_uncertainty_nll']
            losses.append(loss);stats.append({k:float(v.detach()) for k,v in terms.items()});previous=belief
        loss=torch.stack(losses).mean();save('visual_auxiliary_backward',step=step,frame=frame)
        loss.backward()
        for name,p in names:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):raise RuntimeError('Nonfinite auxiliary gradient:'+name)
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),10));optimizer.step()
        model.optimizer_steps.add_(1);model.perception_optimizer_steps.add_(1)
        report['actual_visual_optimizer_updates']+=1
        report['updates'].append(dict(step=step+1,frame=frame,loss=float(loss.detach()),gradient_norm_before_clip=norm,current_terms=stats[-1],
            world_optimizer_steps_unchanged=int(model.world_optimizer_steps)))
        if step%8==7:save('visual_auxiliary_update_committed')
    report['changed_parameter_tensors']={}
    for n,p in names:
        group=n.split('.')[0];report['changed_parameter_tensors'][group]=report['changed_parameter_tensors'].get(group,0)+int(not torch.equal(initial[n],p.detach()))
    parent=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
    parent['state_dict']={k:v.detach().cpu() for k,v in model.state_dict().items()}
    parent['auxiliary_pose_repair']=dict(report,optimizer_state=optimizer.state_dict())
    parent['training_protocol']=dict(parent['training_protocol'],auxiliary_pose_repair=dict(actual_updates=48,source_episode=202611030002,
        full_architecture_retained=True,current_image_only=True,not_world_updates=True,formal_result=False))
    torch.save(parent,D/'checkpoint.pt');report['checkpoint']=dict(path=str(D/'checkpoint.pt'),sha256=hashlib.sha256((D/'checkpoint.pt').read_bytes()).hexdigest())
    save('auxiliary_candidate_exported')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
