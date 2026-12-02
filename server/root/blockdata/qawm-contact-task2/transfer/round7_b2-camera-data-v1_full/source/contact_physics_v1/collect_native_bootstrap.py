"""Bounded native-cube data collection with public inputs and RGB annotations.

Actions are seeded correlated random exploration. Reset curricula are explicit,
not a scripted grasp/release controller. Simulator diagnostics are stored in a
separate file and never appear in the training shard or action sampler.
"""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .native_model.adapter import NativeArmObservationAdapter
from .visual_measurements import rgb_measurements,camera_marker_audit,VIEW_ORDER
from .exploration_curricula import CURRICULA,sample_reset,initial_geometry_audit,near_contact_preflight
from .operating_envelope import metadata as envelope_metadata,project_action,boundary_geometry_audit,physics_violation
from .collection_io import physics_provenance,public_shard,write_shard_atomic,preserve_failed_public_capture,atomic_json


def _public_rgb_images(observation):
    return {name:observation.rgb[0,index].permute(1,2,0).cpu().numpy()
        for index,name in enumerate(VIEW_ORDER)}


def _environment_reward(diagnostic,target_center_m,half_side_m):
    """Declared simulator scalar feedback; not a policy state or pose target."""
    position=np.asarray(diagnostic['object_position_m'])
    target=np.asarray(target_center_m)
    goal=target.copy();goal[2]=diagnostic['support_top_z_m']+half_side_m
    distance=np.linalg.norm(position-goal)
    # Bounded dense task feedback. No success-based action replacement,
    # termination, grasping, hold, or recovery is performed by this function.
    return float(np.exp(-distance/150e-6))


def collect(env,cfg,out,*,episodes=8,steps=24,seed=202610291,
            split='train',qualification=None,curriculum='wide-v1',reference_settings_sha256=None,operating_envelope=None,robot_cad=None,qualification_source=None,check_cancel=lambda:None):
    collection_spec=json.loads(Path(__file__).with_name('FORMAL_PROTOCOL.json').read_text())
    planned=collection_spec['collection']['episodes']
    if episodes!=len(planned) or steps!=collection_spec['collection']['observations_per_episode'] or seed!=int(planned[0]['episode_id']) or split!='train' or curriculum!='centered-positive-clearance-v1' or operating_envelope!='local-contact-v1' or cfg.physics_hz!=4000 or cfg.needle_sdf_resolution!=1024:raise ValueError('Arguments differ from frozen formal collection protocol')
    if cfg.physics_length_unit_m!=1e-3 or cfg.grip_force_limit_n!=3e-8:raise ValueError('Bootstrap must remain original-unit4k-force30n condition')
    if not getattr(env,'native_tip_proxy_audit',None):raise ValueError('The declared native convex proxy must be active')
    out=Path(out);data=out/'dataset';data.mkdir(exist_ok=False)
    adapter=NativeArmObservationAdapter(episode_steps=steps)
    actual_physics=physics_provenance(out,qualification,qualification_source)
    qualified=actual_physics['scene_physics_qualified']
    manifest=dict(schema='qawm-native-rgb-episodes-v1',episodes=[],
        information_condition='public_rgb_robot_calibrated_geometry',
        task='50um cube pick-place on 350um support with real finite-range adhesion',
        collection_policy='random_exploration',annotation_source='visible RGB color components only',
        training_authorization=collection_spec['authorization'],
        scene_physics_qualified=qualified,orientation_qualified=False,
        allowed_training_stage='world_model_after_remaining_gates' if qualified else 'perception_only',
        public_prior='Known cube size/density and fixed support/camera calibration; robot telemetry',
        reward_definition='exp(-object-to-goal-center-distance/150um); simulator scalar training feedback only',
        episode_steps=steps,seed=seed,created_epoch=time.time(),
        control_hz=cfg.control_hz,physics_hz=cfg.physics_hz,
        scene_config=cfg.manifest())
    manifest['actual_physics_provenance']=actual_physics
    manifest['full_native_condition_sha256']=json.loads((out/'full-condition.json').read_text())['full_condition_sha256']
    manifest['expected_episode_steps']=steps
    manifest['declared_public_actuator_constraint']=dict(grip_force_limit_n=cfg.grip_force_limit_n,shared_by_all_future_baselines=True)
    manifest['native_tip_proxy_geometry_condition_sha256']=env.native_tip_proxy_audit['geometry_condition_sha256']
    manifest['collision_representation']='New24adjacent convex Tip slabs per finger; original SDF benchmark kept separate'
    manifest['scene_config']['scope']='Frozen native exploration scene, not learned-policy evaluation'
    manifest['scene_config']['training_authorized']=True
    manifest['reset_curriculum']=dict(name=curriculum,declared_reset_kwargs=collection_spec['collection']['reset_kwargs'],nominal_evaluation_reset_modified=False)
    manifest['preassigned_splits']=[dict(e) for e in planned]
    if curriculum=='centered-positive-clearance-v1':
        audit=json.loads((out/'effective-physics.json').read_text())
        if not reference_settings_sha256 or audit.get('effective_settings_sha256')!=reference_settings_sha256:
            raise RuntimeError('Near-contact collection must match a declared reference settings fingerprint')
        manifest['effective_settings_sha256']=audit['effective_settings_sha256']
        manifest['reference_diagnostic_evidence']='This attempt matched341two-frozen-controls before collection; only its declared local geometry gate, not formal scene qualification'
        manifest['episode_contract']='qawm-formal-centered-rgb-episodes-v1'
        manifest['nominal_evaluation']=False
        manifest['diagnostic_world_fit_note']='Pending independent RGB pose/coverage QA and a separate authorized diagnostic protocol; no global physics/orientation flag promoted'
    rng=np.random.default_rng(seed)
    audit_reset={k:np.asarray(v,dtype=float) if k!='aperture_m' else float(v) for k,v in collection_spec['collection']['reset_kwargs'].items()}
    env.reset(seed=int(planned[0]['episode_id']),**audit_reset)
    calibration_observation=adapter.observe(env)
    first_audit=camera_marker_audit(env,calibration_observation,_public_rgb_images(calibration_observation))
    (out/'collection-camera-audit.json').write_text(json.dumps(first_audit,indent=2))
    manifest['camera_qualified']=bool(first_audit['passed'])
    if not first_audit['passed']:
        raise RuntimeError('Nominal static-marker/camera calibration failed')
    protocol=dict(training_authorized=True,target_marker_camera_qualified=True,
        scene_physics_qualified=qualified,orientation_qualified=False,
        information_condition='public_rgb_robot_calibrated_geometry',
        allowed_training_stage=manifest['allowed_training_stage'],
        camera_qualification_source='collection-camera-audit.json',
        physics_qualification_source=actual_physics['formal_physics_qualification_source'],
        actual_effective_settings_sha256=actual_physics['effective_settings_sha256'],
        scope='Only perception fitting is admitted until contact physics and orientation are separately qualified',
        authorization='User explicitly authorized parallel experiments on 2026-10-29')
    (data/'training-protocol.json').write_text(json.dumps(protocol,indent=2))
    if curriculum=='near-contact-v1':
        near_contact_preflight(env,out/'initial-curriculum-preflight.json')
    if operating_envelope:
        if operating_envelope!='local-contact-v1':raise ValueError('Only frozen public domain is permitted')
        if robot_cad is None:raise ValueError('Declared robot CAD is required')
        boundary_geometry_audit(env,robot_cad,out/'operating-envelope-boundary-QA.json')
        manifest['operating_envelope']=envelope_metadata(env.support_top_z_m)
        manifest['collection_policy']='seeded_correlated_random_with_static_public_command_projection'
        manifest['diagnostic_training_only']=True
        manifest['nominal_task2_benchmark']=False
        manifest['task']='Diagnostic bounded local contact; not nominal pick-place or success demonstrations'
        manifest['preassigned_splits']=[dict(e) for e in planned]
        manifest['world_fit_allowed']=False
        manifest['world_fit_note']='Requires separate diagnostic training protocol and frozen RGB pose labels; no global physics/orientation qualification'
        (data/'manifest.json').write_text(json.dumps(manifest,indent=2))
    for episode in range(episodes):
        check_cancel()
        episode_seed=int(planned[episode]['episode_id'])
        episode_split=planned[episode]['split']
        rng=np.random.default_rng(episode_seed)
        # Near-object reset curriculum is declared and physically ungrasped.
        # It does not move the object or automatically complete any task stage.
        sampled={k:np.asarray(v,dtype=float) if k!='aperture_m' else float(v) for k,v in collection_spec['collection']['reset_kwargs'].items()}
        offset=sampled['hand_offset_m'];opening=sampled['aperture_m'];object_offset=sampled['object_offset_xy_m']
        env.reset(seed=episode_seed,**sampled)
        if curriculum=='centered-positive-clearance-v1':
            geometry=initial_geometry_audit(env)
            with (out/'isolated-initial-geometry.jsonl').open('a') as stream:stream.write(json.dumps(dict(episode_id=episode_seed,**geometry))+'\n')
            if not geometry['clear']:raise RuntimeError('Episode initial collision geometry overlaps before first action')
        observation=adapter.observe(env)
        images=_public_rgb_images(observation)
        observations={key:[value[0].cpu().clone()] for key,value in observation.__dict__.items()}
        xy,visible,_=rgb_measurements(images)
        keypoints=[torch.from_numpy(xy)];visibility=[torch.from_numpy(visible)]
        actions=[];rewards=[];action=np.zeros(5)
        with (out/'isolated-collection-diagnostics.jsonl').open('a') as diagnostics:
            try:
                for step in range(steps-1):
                    check_cancel()
                    # Independent random action process, no state/diagnostic read.
                    if step%4==0:
                        action=np.clip(.4*action+.6*rng.normal(0.,.55,5),-1,1)
                    requested=action.copy()
                    effective=project_action(requested,env.commanded_position_m,env.commanded_aperture_m,cfg,env.support_top_z_m) if operating_envelope else requested
                    diagnostic=env.step(effective)
                    isolated_contacts=env.finger_contact_diagnostic() if cfg.physics_rate_contact_audit else None
                    observation=adapter.observe(env)
                    images=_public_rgb_images(observation)
                    xy,visible,_=rgb_measurements(images)
                    for key,value in observation.__dict__.items():observations[key].append(value[0].cpu().clone())
                    keypoints.append(torch.from_numpy(xy));visibility.append(torch.from_numpy(visible))
                    actions.append(torch.as_tensor(effective.copy(),dtype=torch.float32))
                    rewards.append([_environment_reward(diagnostic,env.target_position_m,cfg.ball_radius_m)])
                    diagnostics.write(json.dumps(dict(episode_id=episode_seed,step=step+1,
                        purpose='isolated diagnostics; not part of policy/training observation',
                        diagnostic=diagnostic,finger_contact_audit=isolated_contacts,requested_action=requested.tolist(),effective_action=effective.tolist()))+'\n')
                    violation=physics_violation(diagnostic) if operating_envelope else None
                    if diagnostic.get('independent_mesh_geometry_QA',{}).get('passed') is not True:violation=violation or dict(reason='independent_mesh_geometry_violation_or_missing')
                    if violation:
                        preserve_failed_public_capture(data,manifest,episode_seed,episode_split,observations,actions,rewards,keypoints,visibility,violation['reason'])
                        (out/'operating-envelope-violation.json').write_text(json.dumps(dict(episode_id=episode_seed,step=step+1,violation=violation,scope='Isolated physics QA; dataset rejected in full, no selected successful prefix'),indent=2))
                        raise RuntimeError('Operating envelope physical QA violation; no further trials')
            except BaseException as error:
                try:
                    preserve_failed_public_capture(data,manifest,episode_seed,episode_split,observations,actions,rewards,keypoints,visibility,type(error).__name__)
                except Exception as capture_error:
                    atomic_json(out/'public-capture-preservation-error.json',dict(scope='Incomplete interrupted public buffers retained only as an error, never silently truncated',error=str(capture_error),original_error_type=type(error).__name__))
                raise
        shard=public_shard(observations,actions,rewards,keypoints,visibility)
        filename=f'episode-{episode_seed}.pt';path=data/filename
        shard_sha256=write_shard_atomic(path,shard)
        manifest['episodes'].append(dict(episode_id=str(episode_seed),reset_group=f'{episode_split}-{curriculum}-{episode_seed}',
            split=episode_split,shard=filename,sha256=shard_sha256,
            collection_policy=manifest['collection_policy'],all_controls_physics_qa_passed=True,annotation_source='rgb_visible_annotation',
            reset=dict(hand_offset_m=offset.tolist(),object_offset_xy_m=object_offset.tolist(),aperture_m=opening),
            frame_count=steps,visible_counts=shard['labels']['keypoints_visible'].sum(0).tolist()))
        tmp=data/'manifest.json.tmp';tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False));tmp.replace(data/'manifest.json')
        (out/'collection-status.json').write_text(json.dumps(dict(completed_episodes=episode+1,
            requested_episodes=episodes,steps_per_episode=steps,split=split,updated_epoch=time.time()),indent=2))
    return dict(dataset_manifest=str(data/'manifest.json'),episodes=len(manifest['episodes']),
        actual_training_updates=0,scene_physics_qualified=qualified,
        allowed_training_stage=manifest['allowed_training_stage'])
