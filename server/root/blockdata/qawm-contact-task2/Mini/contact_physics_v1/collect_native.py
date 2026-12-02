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
            split='train',qualification=None,check_cancel=lambda:None):
    out=Path(out);data=out/'dataset';data.mkdir(exist_ok=False)
    adapter=NativeArmObservationAdapter(episode_steps=steps)
    qualified=bool(qualification and qualification.get('passed'))
    manifest=dict(schema='qawm-native-rgb-episodes-v1',episodes=[],
        information_condition='public_rgb_robot_calibrated_geometry',
        task='50um cube pick-place on 350um support with real finite-range adhesion',
        collection_policy='random_exploration',annotation_source='visible RGB color components only',
        training_authorization='User 2026-10-29: 开始速速推进实验，并行进展',
        scene_physics_qualified=qualified,orientation_qualified=False,
        allowed_training_stage='world_model_after_remaining_gates' if qualified else 'perception_only',
        public_prior='Known cube size/density and fixed support/camera calibration; robot telemetry',
        reward_definition='exp(-object-to-goal-center-distance/150um); simulator scalar training feedback only',
        episode_steps=steps,seed=seed,created_epoch=time.time(),
        control_hz=cfg.control_hz,physics_hz=cfg.physics_hz,
        scene_config=cfg.manifest())
    manifest['scene_config']['scope']='Frozen native exploration scene, not learned-policy evaluation'
    manifest['scene_config']['training_authorized']=True
    rng=np.random.default_rng(seed)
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
        qualification_source='collection-camera-audit.json',
        scope='Only perception fitting is admitted until contact physics and orientation are separately qualified',
        authorization='User explicitly authorized parallel experiments on 2026-10-29')
    (data/'training-protocol.json').write_text(json.dumps(protocol,indent=2))
    for episode in range(episodes):
        check_cancel()
        episode_seed=seed+episode
        episode_split=('prediction_holdout' if episode%4==3 else 'train') if split=='pilot' else split
        # Near-object reset curriculum is declared and physically ungrasped.
        # It does not move the object or automatically complete any task stage.
        offset=np.r_[rng.uniform(-15e-6,15e-6,2),rng.uniform(10e-6,70e-6)]
        opening=float(rng.uniform(80e-6,140e-6))
        object_offset=rng.uniform(-25e-6,25e-6,2)
        env.reset(seed=episode_seed,hand_offset_m=offset,aperture_m=opening,object_offset_xy_m=object_offset)
        observation=adapter.observe(env)
        images=_public_rgb_images(observation)
        observations={key:[value[0].cpu().clone()] for key,value in observation.__dict__.items()}
        xy,visible,_=rgb_measurements(images)
        keypoints=[torch.from_numpy(xy)];visibility=[torch.from_numpy(visible)]
        actions=[];rewards=[];action=np.zeros(5)
        with (out/'isolated-collection-diagnostics.jsonl').open('a') as diagnostics:
            for step in range(steps-1):
                check_cancel()
                # Independent random action process, no state/diagnostic read.
                if step%4==0:
                    action=np.clip(.4*action+.6*rng.normal(0.,.55,5),-1,1)
                diagnostic=env.step(action)
                observation=adapter.observe(env)
                images=_public_rgb_images(observation)
                xy,visible,_=rgb_measurements(images)
                for key,value in observation.__dict__.items():observations[key].append(value[0].cpu().clone())
                keypoints.append(torch.from_numpy(xy));visibility.append(torch.from_numpy(visible))
                actions.append(torch.as_tensor(action.copy(),dtype=torch.float32))
                rewards.append([_environment_reward(diagnostic,env.target_position_m,cfg.ball_radius_m)])
                diagnostics.write(json.dumps(dict(episode_id=episode_seed,step=step+1,
                    purpose='isolated diagnostics; not part of policy/training observation',
                    diagnostic=diagnostic))+'\n')
        shard=dict(observations={key:torch.stack(value) for key,value in observations.items()},
            actions=torch.stack(actions),rewards=torch.tensor(rewards,dtype=torch.float32),
            labels=dict(keypoints_xy_px=torch.stack(keypoints),keypoints_visible=torch.stack(visibility)))
        filename=f'episode-{episode_seed}.pt';path=data/filename
        torch.save(shard,path)
        manifest['episodes'].append(dict(episode_id=str(episode_seed),reset_group=f'{episode_split}-random-curriculum-{episode_seed}',
            split=episode_split,shard=filename,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            collection_policy='random_exploration',annotation_source='rgb_visible_annotation',
            reset=dict(hand_offset_m=offset.tolist(),object_offset_xy_m=object_offset.tolist(),aperture_m=opening),
            frame_count=steps,visible_counts=shard['labels']['keypoints_visible'].sum(0).tolist()))
        tmp=data/'manifest.json.tmp';tmp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False));tmp.replace(data/'manifest.json')
        (out/'collection-status.json').write_text(json.dumps(dict(completed_episodes=episode+1,
            requested_episodes=episodes,steps_per_episode=steps,split=split,updated_epoch=time.time()),indent=2))
    return dict(dataset_manifest=str(data/'manifest.json'),episodes=len(manifest['episodes']),
        actual_training_updates=0,scene_physics_qualified=qualified,
        allowed_training_stage=manifest['allowed_training_stage'])
