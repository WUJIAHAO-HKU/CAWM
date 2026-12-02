"""Full causal observed-history -> image-free H1/5/10 joint objective."""
import torch
import torch.nn.functional as F
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from full_model import project_points,project_cube_corners,InvalidPhysicalTrainingChain
from joint_losses import current_visual_losses,masked_mean,symmetric_corner_loss,gaussian_reprojection_nll,event_loss,visual_attachment_bag_loss,MEASUREMENT_SIGMA_PX

DEFAULT_WEIGHTS=dict(heatmap=1.,coordinate=1.,visibility=1.,current_corners=1.,current_uncertainty_nll=.01,raw_neural_CAD_nonpenetration=1.,
    motion_COM=1.,motion_corners=1.,public_robot=1.,visible_events=1.,reward=1.,belief_consistency=1.,
    residual_regularization=.01,future_uncertainty_nll=.01,future_measurement_availability=1.)


def observation_at(episode,index,device):
    return PublicObservation.from_dict({k:(v[index] if episode.get('batched',False) else v[index:index+1]).to(device) for k,v in episode['raw']['observations'].items()})


def batch_windows(samples,burn_in,horizon):
    """Stack time-aligned causal windows; no frame padding or future smoothing."""
    # samples contains (public_episode, original_start). Grounding uses burn=H=0
    # and each sampled current frame; joint uses common burn/H for all rows.
    length=burn_in+horizon+1
    def stack_section(section,keys,count):
        return {k:torch.stack([episode[section][k][start:start+count] for episode,start in samples],1) for k in keys}
    observations={k:torch.stack([episode['raw']['observations'][k][start:start+length] for episode,start in samples],1)
        for k in samples[0][0]['raw']['observations']}
    labels={k:torch.stack([episode['raw']['labels'][k][start:start+length] for episode,start in samples],1)
        for k in ('keypoints_xy_px','keypoints_visible')}
    actions=torch.stack([e['raw']['actions'][s:s+length-1] for e,s in samples],1)
    rewards=torch.stack([e['raw']['rewards'][s:s+length-1] for e,s in samples],1)
    return dict(batched=True,raw=dict(observations=observations,labels=labels,actions=actions,rewards=rewards),
        feedback_rewards=torch.stack([e.get('feedback_rewards',e['raw']['rewards'])[s:s+length-1] for e,s in samples],1),
        fit=stack_section('fit',samples[0][0]['fit'],length),
        events=stack_section('events',samples[0][0]['events'],length-1),
        qa=torch.stack([e['qa'][s:s+length-1] for e,s in samples],1))


def frame_context(model,episode,frame,burn_in,device):
    belief=None;visual={};support=[]
    for t in range(max(0,frame-burn_in),frame+1):
        o=observation_at(episode,t,device)
        belief=model.observe(o,belief,initial_velocity_is_known_zero=False)
        terms,counts=current_visual_losses(model,belief,o,episode['raw']['labels'],episode['fit'],t,batched=episode.get('batched',False))
        for k,v in terms.items():visual[k]=visual.get(k,0)+v
        support.append(counts)
    visual={k:v/len(support) for k,v in visual.items()}
    return belief,visual,support,o


def screen_neural_window(model,episode,start,burn_in,device):
    """Cheap causal neural-readiness pass only; no future labels or physics.

    The trainer logs every draw/rejection before collecting a true B4. It then
    recomputes all accepted rows WITH gradients in one batched forward.
    """
    belief=None
    with torch.no_grad():
        for frame in range(start,start+burn_in+1):
            belief=model.observe(observation_at(episode,frame,device),belief)
    report=dict(geometry_valid=belief.geometry_valid.detach().cpu().tolist(),
        fresh_geometry_valid=belief.fresh_geometry_valid.detach().cpu().tolist(),
        velocity_valid=belief.velocity_valid.detach().cpu().tolist())
    return bool(belief.geometry_valid.all() and belief.velocity_valid.all()),report


def screen_physical_window(model,episode,start,burn_in,horizon,device):
    """Causal physical preflight used only to curate full-H training windows.

    The preflight starts from the same observed-history belief as the actual
    objective and evaluates the complete image-free hybrid rollout without
    reading future observations or labels.  A row is admitted only when every
    requested physical step passes the integrated baseline/position/residual
    feasibility gate.  This preserves the formal whole-horizon contract while
    avoiding repeated optimizer attempts on windows that the frozen physics
    chain will reject deterministically.
    """
    frame=start+burn_in
    belief,_,_,_=frame_context(model,episode,frame,burn_in,device)
    if not bool(belief.geometry_valid.all()) or not bool(belief.velocity_valid.all()):
        return False,dict(physical_step_validity=[],physical_rejected='neural_readiness')
    action_window=episode['raw']['actions'][frame:frame+horizon]
    actions=action_window[None].to(device)
    previous_abort=getattr(model,'training_abort_on_invalid_chain',False)
    model.training_abort_on_invalid_chain=True
    try:
        with torch.no_grad():
            prediction=model.imagine(belief,actions)
    except InvalidPhysicalTrainingChain as error:
        return False,dict(physical_step_validity=error.validity,
            physical_rejected='requested_full_physical_horizon_failed')
    finally:
        model.training_abort_on_invalid_chain=previous_abort
    valid=prediction.step_validity.detach().bool().cpu().tolist()
    ok=bool(prediction.step_validity.all())
    return ok,dict(physical_step_validity=valid,
        physical_rejected=None if ok else 'requested_full_physical_horizon_failed')


def grounding_objective(model,episode,frame,burn_in,device,weights=None):
    weights=weights or DEFAULT_WEIGHTS
    belief,terms,support,o=frame_context(model,episode,frame,burn_in,device)
    return sum(weights[k]*v for k,v in terms.items()),dict(terms={k:float(v.detach()) for k,v in terms.items()},
        image_support=support,neural_geometry_valid=belief.geometry_valid.detach().cpu().tolist(),
        fresh_geometry_valid=belief.fresh_geometry_valid.detach().cpu().tolist(),velocity_valid=belief.velocity_valid.detach().cpu().tolist())


def full_joint_objective(model,episode,start,burn_in,horizon,device,weights=None):
    """Future RGB is evaluated only AFTER the full image-free rollout.

    Loss masks retain every offset; invalid physics creates a false prefix,
    never a usable transition. No fitter output is passed to model.observe.
    """
    weights=weights or DEFAULT_WEIGHTS;frame=start+burn_in
    belief,terms,support,o=frame_context(model,episode,frame,burn_in,device)
    stats=dict(frame=frame,H=horizon,image_support=support,
        neural_geometry_valid=belief.geometry_valid.detach().cpu().tolist(),velocity_valid=belief.velocity_valid.detach().cpu().tolist())
    if not bool(belief.geometry_valid.all()) or not bool(belief.velocity_valid.all()):
        return None,None,dict(**stats,rejected='neural_geometry_or_consecutive_velocity_not_ready')
    batched=episode.get('batched',False)
    take=lambda values,index:values[index] if batched else values[index:index+1]
    action_window=episode['raw']['actions'][frame:frame+horizon]
    actions=(action_window.transpose(0,1) if batched else action_window[None]).to(device)
    previous_abort=getattr(model,'training_abort_on_invalid_chain',False)
    model.training_abort_on_invalid_chain=True
    try:prediction=model.imagine(belief,actions)
    except InvalidPhysicalTrainingChain as error:
        return None,None,dict(**stats,rejected='requested_full_physical_horizon_failed',
            computed_controls=error.step,computed_step_validity=error.validity,
            requested_H=horizon,no_uncomputed_physics_offsets_fabricated=True)
    finally:model.training_abort_on_invalid_chain=previous_abort
    if not bool(prediction.step_validity.all()):
        return None,None,dict(**stats,rejected='requested_full_physical_horizon_failed',
            requested_H=horizon,computed_controls=horizon,computed_step_validity=prediction.step_validity.detach().cpu().tolist())
    prefix=prediction.feasible.clone();qa=episode['qa'][frame:frame+horizon].to(device)
    prefix=prefix&(qa.cumprod(0).bool().transpose(0,1) if batched else qa.cumprod(0).bool()[None])
    if not bool(prefix.all()):
        return None,None,dict(**stats,rejected='requested_full_horizon_quality_mask_failed',computed_controls=horizon)
    fit=episode['fit'];values={k:[] for k in DEFAULT_WEIGHTS if k not in terms};offsets=[];motion_support=0
    motion_rows=torch.zeros(len(actions),device=device,dtype=torch.bool)
    # Future posterior is a stop-gradient training target. Its images cannot
    # influence any action/state of the already completed imagined trajectory.
    posterior=belief.detach()
    for k in range(horizon):
        f=frame+k+1;future=observation_at(episode,f,device);valid=prefix[:,k]
        point=prediction.object_position_m[:,k];q=prediction.object_quaternion_wxyz[:,k]
        pixel,depth=project_points(point[:,None],future.intrinsic,future.camera_to_world)
        pixel=pixel[:,:,0];depth=depth[:,:,0]
        visible=take(fit['com_projection_visible'],f).to(device).bool()&take(fit['fit_valid'],f)[:,None].to(device).bool()&valid[:,None]&(depth>1e-9)
        target=take(fit['com_projection_px'],f).to(pixel)
        mloss,n=masked_mean(((pixel-target)/MEASUREMENT_SIGMA_PX).square().sum(-1),visible)
        values['motion_COM'].append(mloss);motion_support+=int(n);motion_rows=motion_rows|visible.any(-1)
        corners,cdepth=project_cube_corners(point,q,future.intrinsic,future.camera_to_world,model.cfg.cube_half_side_m)
        cmask=take(fit['object_corners_visible'],f).to(corners)*take(fit['fit_valid'],f)[:,None,None].to(corners)*valid[:,None,None]*(cdepth>1e-9)
        closs,_=symmetric_corner_loss(corners,take(fit['object_corners_px'],f).to(corners),cmask,model.cfg.image_size)
        values['motion_corners'].append(closs)
        robot=prediction.states[k]
        rloss=((robot.finger_tip_m-future.finger_tip_m)/model.cfg.position_scale_m).square().mean((1,2))
        rloss=rloss+((robot.commanded_position_m-future.commanded_position_m)/model.cfg.position_scale_m).square().mean(-1)
        values['public_robot'].append(masked_mean(rloss,valid)[0])
        ev=episode['events'];emask=take(ev['event_mask'],frame+k).to(device)*valid[:,None,None]
        eloss,ecount=event_loss(prediction.event_logits[:,k],take(ev['event_target'],frame+k).to(device),emask,
            take(ev['event_confidence'],frame+k).to(device))
        eloss = eloss + .5 * visual_attachment_bag_loss(prediction.event_logits[:,k],take(ev['attachment_target'],frame+k).to(device),take(ev['attachment_mask'],frame+k).to(device)*valid[:,None,None])
        values['visible_events'].append(eloss)
        reward=take(episode.get('feedback_rewards',episode['raw']['rewards']),frame+k).to(device).squeeze(-1)
        values['reward'].append(masked_mean((prediction.reward[:,k]-reward).square(),valid)[0])
        nll,cal=gaussian_reprojection_nll(point,prediction.uncertainty[:,k],target,visible,future.intrinsic,future.camera_to_world)
        values['future_uncertainty_nll'].append(nll)
        availability=take(fit['com_projection_visible'],f).all(-1).to(device)
        marker=take(episode['raw']['labels']['keypoints_visible'],f)[:,:,1].all(-1).to(device)
        availability=torch.stack((availability,marker),-1).to(point.dtype)
        av=F.binary_cross_entropy_with_logits(prediction.predicted_visibility_logits[:,k],availability,reduction='none')
        values['future_measurement_availability'].append(masked_mean(av,valid)[0])
        with torch.no_grad():posterior=model.observe(future,posterior)
        target_belief=posterior.detach()
        imagined=prediction.beliefs[k]
        consistency=(imagined.hidden-target_belief.hidden).square().mean(-1)
        consistency=consistency+(imagined.graph_nodes-target_belief.graph_nodes).square().mean((1,2))
        consistency=consistency+(imagined.graph_edges-target_belief.graph_edges).square().mean((1,2))
        values['belief_consistency'].append(masked_mean(consistency,valid&target_belief.geometry_valid.all(-1))[0])
        cap=model.cfg.mass_kg*model.cfg.residual_delta_v_cap_m_s
        values['residual_regularization'].append(masked_mean((prediction.residual_impulse[:,k]/cap).square().mean((1,2)),valid)[0])
        offsets.append(dict(offset=k+1,physics_and_QA_valid=valid.detach().cpu().tolist(),COM_reference_views=int(n),
            corner_reference_points=int(cmask.sum()),event_support=ecount,uncertainty_calibration=cal,
            future_posterior_used_as_stopgradient_target=True))
    terms.update({k:torch.stack(v).mean() for k,v in values.items()})
    if not bool(motion_rows.all()):
        return None,None,dict(**stats,rejected='not_all_effective_batch_rows_have_valid_motion_supervision',offsets=offsets,motion_row_support=motion_rows.detach().cpu().tolist())
    motion=terms['motion_COM']+terms['motion_corners']
    if not motion.requires_grad:raise RuntimeError('Motion loss detached from learned observation/dynamics')
    loss=sum(weights[k]*v for k,v in terms.items())
    return loss,motion,dict(**stats,offsets=offsets,motion_reference_views=motion_support,motion_row_support=motion_rows.detach().cpu().tolist(),
        terms={k:float(v.detach()) for k,v in terms.items()},
        geometry_input='learned dual RGB COM/orientation; offline fitter is target-only',
        future_input_boundary='all image-free rollout steps computed before detached future posterior targets')

