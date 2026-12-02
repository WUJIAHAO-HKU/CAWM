"""Frozen validation-only forward qualification; no adaptation or task actions."""
import argparse,json,math,os,sys,time
from pathlib import Path
from evaluation_contract import atomic_json,sha,verify_file


def module_training_receipt(package,plan):
    active={n.split('.')[0] for n,p in package.model.named_parameters() if p.requires_grad}
    found={k:dict(finite_nonzero_gradient=False,actual_delta=False) for k in active};reward_feedback=False
    logs=[]
    for binding in plan['training_evidence_logs']:
        file=verify_file(binding);logs.append(binding)
        with file.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row.get('optimizer_committed') is not True:continue
                for group,e in row.get('evidence',{}).items():
                    if group not in found:continue
                    maximum=e.get('gradient_abs_max')
                    good=maximum is not None and math.isfinite(maximum) and maximum>0 and e.get('nonzero_gradient_tensors',0)>0
                    found[group]['finite_nonzero_gradient'] |= good
                    found[group]['actual_delta'] |= good and e.get('changed_tensors',0)>0
                if row.get('phase_key') in ('H1','H5','H10') and math.isfinite(row.get('stats',{}).get('terms',{}).get('reward',float('nan'))):
                    reward_feedback=True
    missing=[k for k,v in found.items() if not all(v.values())]
    # Context parameters are new active observation tensors. Aggregate 'vision'
    # logs alone do not prove they received gradients or changed individually.
    import torch
    payload=torch.load(verify_file(plan['checkpoint']),map_location='cpu',weights_only=True)
    from full_model import FullVisualQAWMContact
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan['fitting_seed'])
        if plan['variant']=='M0':initial=FullVisualQAWMContact(package.model.cfg)
        else:
            from ablation_variants import build_variant
            initial=build_variant(package.model.cfg,plan['variant'])
    initial_state=initial.state_dict();del initial
    prefixes=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
    names=[n for n,p in package.model.named_parameters()]
    grouped={'vision':[n for n in names if n.startswith(prefixes)],'other':[n for n in names if not n.startswith(prefixes)]}
    optimizer=payload['resume']['optimizer'];by_name={}
    for group in optimizer['param_groups']:
        group_names=grouped[group['qawm_role']]
        if len(group_names)!=len(group['params']):raise ValueError('Actual optimizer/parameter ordering differs; cannot infer context evidence')
        for name,index in zip(group_names,group['params']):by_name[name]=optimizer['state'].get(index,{})
    context={}
    for name in names:
        if not name.startswith('vision.context.'):continue
        current=payload['state_dict'][name];moment=by_name[name].get('exp_avg_sq')
        delta=float((current-initial_state[name]).abs().max())
        finite=moment is not None and bool(torch.isfinite(moment).all())
        historical_nonzero=finite and bool((moment>0).any())
        context[name]=dict(actual_parameter_delta_max=delta,finite_Adam_second_moment=finite,
                           nonzero_recorded_gradient_history=historical_nonzero,
                           evidence='Exact fresh seed/variant initialization difference + stored Adam second moment; no invented per-layer log')
    context_pass=len(context)==4 and all(e['actual_parameter_delta_max']>0 and e['nonzero_recorded_gradient_history'] for e in context.values())
    return dict(passed=not missing and reward_feedback and all(found.get('reward_head',{}).values()) and context_pass,
                modules=found,missing_active_modules=missing,actual_joint_scalar_reward_term_recorded=reward_feedback,
                spatial_context_parameter_evidence=context,spatial_context_trained=context_pass,logs=logs)


def load_public_reference(plan,key):
    from joint_data import PublicJointEpisodes
    ready=json.loads(verify_file(plan[key]).read_text())
    if ready['camera_condition_sha256']!=plan['sensor_contract']['sha256']:
        raise ValueError('Independent data has another camera')
    b=ready
    return PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
        b['quality']['path'],b['quality']['sha256'],events=b.get('events',{}).get('path'),event_sha=b.get('events',{}).get('sha256'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text());out=a.output;out.mkdir(parents=True,exist_ok=True)
    # Dispatcher holds the native shared lease around this complete owned worker.
    if os.environ.get('QAWM_EVALUATION_LEASE_OWNER')!='1':raise RuntimeError('Owned exclusive evaluation lease required')
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch
    from policy_package import FloatPolicyPackage
    package=FloatPolicyPackage(plan,device='cuda:0',qualification_only=True)
    rules=json.loads(verify_file(plan['qualification_rules']).read_text())
    expected_rules=dict(parent_campaign_manifest_sha256=plan['campaign_manifest']['sha256'],
        model_source_sha256=plan['model_source']['sha256'],architecture=plan['expected_architecture'],
        sensor_contract_sha256=plan['sensor_contract']['sha256'],reset_catalogue_sha256=plan['reset_catalogue']['sha256'])
    if any(rules.get(k)!=v for k,v in expected_rules.items()):raise ValueError('Qualification parent/source/architecture binding mismatch')
    data=load_public_reference(plan,'validation_ready')
    expected=[str(x) for x in rules['learned_observation']['episodes']]
    if [str(e['entry']['episode_id']) for e in data.episodes]!=expected:
        raise ValueError('All four registered validation episodes required, no replacement')
    from full_model import _triangulate
    from Mini.contact_physics_v1.native_model.contracts import PublicObservation
    before_flags={k:bool(getattr(package.model,k)) for k in ('scene_qualified','target_marker_qualified','orientation_qualified')}
    rows=[];counts={};object_errors=[];goal_errors=[];reference_frames=joint_pass=0
    for episode in data.episodes:
        eid=str(episode['entry']['episode_id']);counts[eid]=dict(assigned_frames=len(episode['raw']['observations']['rgb']),reference_supported=0,gate_pass=0)
        previous=None
        for frame in range(counts[eid]['assigned_frames']):
            o=PublicObservation(**{k:v[frame:frame+1].to('cuda:0') for k,v in episode['raw']['observations'].items()})
            with torch.no_grad():
                belief=package.model.observe(o,previous,initial_velocity_is_known_zero=False);previous=belief
                targets=episode['raw']['labels']['keypoints_xy_px'][frame:frame+1].to('cuda:0').clone()
                visible=episode['raw']['labels']['keypoints_visible'][frame:frame+1].to('cuda:0').bool().clone()
                targets[:,:,0]=episode['fit']['com_projection_px'][frame:frame+1].to('cuda:0')
                visible[:,:,0]=episode['fit']['com_projection_visible'][frame:frame+1].to('cuda:0').bool()&episode['fit']['fit_valid'][frame].to('cuda:0').bool()
                reference,_,rg=_triangulate(targets,o.intrinsic,o.camera_to_world,return_diagnostics=True)
                learned,_,lg=_triangulate(belief.keypoint_pixels,o.intrinsic,o.camera_to_world,return_diagnostics=True)
                supported=bool(visible.all() and rg['valid'].all())
                confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
                passed=bool(supported and lg['valid'].all() and (confidence>=.5).all() and (lg['reprojection_px']<=3).all())
                pixel_error=(belief.keypoint_pixels-targets).norm(dim=-1)
                record=dict(episode_id=eid,frame=frame,valid_reference_pair=supported,model_joint_gate_pass=passed,
                    reference_visible=visible.cpu().tolist(),learned_confidence=confidence.cpu().tolist(),
                    learned_reprojection_px=lg['reprojection_px'].cpu().tolist(),
                    reference_positive_depth=(rg['depth_m']>0).cpu().tolist(),
                    per_view_pixel_error=pixel_error.cpu().tolist(),object_COM_error_m=None,goal_error_m=None)
                if supported:
                    reference_frames+=1;counts[eid]['reference_supported']+=1
                if passed:
                    errors=(learned-reference).norm(dim=-1)[0]
                    oe,ge=float(errors[0]),float(errors[1]);object_errors.append(oe);goal_errors.append(ge)
                    record.update(object_COM_error_m=oe,goal_error_m=ge)
                    joint_pass+=1;counts[eid]['gate_pass']+=1
                rows.append(record)
    from run_independent_evaluation import distribution
    threshold=rules['learned_observation'];object_stats=distribution(object_errors);goal_stats=distribution(goal_errors)
    fraction=joint_pass/reference_frames if reference_frames else 0.
    observed=bool(reference_frames>=threshold['minimum_frames_with_valid_object_and_goal_references']
        and all(c['reference_supported']>=threshold['minimum_supported_frames_per_episode'] for c in counts.values())
        and fraction>=threshold['minimum_joint_object_goal_gate_pass_fraction']
        and all(s['mean'] is not None and s['mean']<=threshold['maximum_mean_error_m'] and s['p95']<=threshold['maximum_p95_error_m'] for s in [object_stats,goal_stats]))
    training=module_training_receipt(package,plan)
    native=None;native_pass=False
    if plan.get('validation_condition_receipt',{}).get('path'):
        native=json.loads(verify_file(plan['validation_condition_receipt']).read_text())
        hashes=dict(camera_condition_sha256=plan['sensor_contract']['sha256'],native_scene_manifest_sha256=plan['native_scene']['sha256'],
            full_native_condition_sha256=plan['full_native_condition_sha256'],reset_catalogue_sha256=plan['reset_catalogue']['sha256'],runtime_manifest_sha256=plan['runtime']['sha256'])
        checks=native.get('validation_initial_checks',{})
        native_pass=bool(all(native.get(k)==v for k,v in hashes.items()) and native.get('full_rate_QA_enabled') is True
            and native.get('physics_ticks_per_control')==400 and native.get('all_QA_failures_retained') is True
            and set(checks)==set(expected) and all(all(v.get(k) is True for k in ('sensor','FK','positive_depth','initial_geometry')) for v in checks.values()))
    after_flags={k:bool(getattr(package.model,k)) for k in before_flags}
    if before_flags!=after_flags:raise RuntimeError('Qualification modified global model flags')
    report=dict(schema='qawm-actual-validation-qualification-receipt-v1',scope='formal_validation',
        phase='qualified' if observed and training['passed'] and native_pass else 'needs_qualification',
        learned_observation_validated=observed,reward_head_trained=training['passed'],declared_native_condition_validated=native_pass,
        checkpoint_sha256=plan['checkpoint']['sha256'],sensor_contract_sha256=plan['sensor_contract']['sha256'],
        model_source_sha256=plan['model_source']['sha256'],rules_sha256=plan['qualification_rules']['sha256'],
        validation_ready_sha256=plan['validation_ready']['sha256'],registered_validation_IDs=expected,
        per_episode=counts,reference_frames=reference_frames,gate_pass_frames=joint_pass,joint_gate_pass_fraction=fraction,
        object_COM_3D=object_stats,goal_3D=goal_stats,raw_frames=rows,training_evidence=training,native_condition=native,
        global_flags_before=before_flags,global_flags_after=after_flags,optimizer_updates=0,test_outcomes_used=False,
        scope_limitation='Frozen campaign/sensor/source simulated-condition consistency; not global contact fidelity or real-world qualification')
    atomic_json(out/'qualification.json',report);atomic_json(out/'status.json',dict(phase=report['phase'],optimizer_updates=0,complete=report['phase']=='qualified'))


if __name__=='__main__':main()
