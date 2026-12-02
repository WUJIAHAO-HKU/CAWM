"""Synthetic reader fixtures exercise admission only; never a BC training corpus."""
import json
import numpy as np
import pytest
import torch
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from Mini.contact_physics_v1.native_model.data import SCHEMA,sha256_file
from Mini.contact_physics_v1.baselines.adapter import encode_observation,STATE_DIM
from Mini.contact_physics_v1.baselines.data import SuccessfulEpisodes
from Mini.contact_physics_v1.baselines.pi05_inputs import NativeCubePi05Inputs,PadActionsAfterStateTokenization


def raw_episode(length=5,size=32):
    z=lambda *shape:torch.zeros(length,*shape)
    action=torch.arange(length-1).float()[:,None].expand(-1,5)/10
    prev=torch.cat((torch.zeros(1,5),action),0)
    obs=dict(rgb=torch.arange(length,dtype=torch.uint8)[:,None,None,None,None].expand(-1,2,3,size,size).clone(),
        intrinsic=torch.tensor([[30.,0.,16.],[0.,30.,16.],[0.,0.,1.]]).repeat(length,2,1,1),
        camera_to_world=torch.eye(4).repeat(length,2,1,1),finger_tip_m=z(2,3),hand_position_m=z(3),
        hand_yaw_rad=z(1),joint_position_rad=z(7),joint_velocity_rad_s=z(7),finger_joint_position_m=z(2),
        finger_joint_velocity_m_s=z(2),commanded_position_m=z(3),commanded_yaw_rad=z(1),
        commanded_aperture_m=z(1),previous_action=prev,support_plane_z_m=z(1),support_center_xy_m=z(2),
        support_half_width_m=torch.full((length,1),175e-6),tabletop_plane_z_m=z(1),time_remaining=torch.ones(length,1))
    return dict(observations=obs,actions=action,rewards=torch.zeros(length-1,1))


def manifest(tmp_path,*,policy="human_visual_demo",eligible=True,stable=True):
    raw=raw_episode();shard=tmp_path/"episode.pt";torch.save(raw,shard)
    proof=tmp_path/"success.json"
    proof.write_text(json.dumps(dict(schema="qawm-cube-success-evidence-v1",episode_id="test-only",
        task="native_cube_pick_place",task_success=True,tool_separated=True,post_withdrawal_stable=stable,
        protocol_sha256="fixture-protocol",evaluator_revision="test-only")))
    entry=dict(episode_id="test-only",reset_group="test-only-group",split="train",collection_policy=policy,
        source_policy_input_contract="public_rgb_robot_calibrated_geometry",imitation_eligible=eligible,
        shard=shard.name,sha256=sha256_file(shard),success_evidence=dict(path=proof.name,sha256=sha256_file(proof)))
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(schema=SCHEMA,information_condition="public_rgb_robot_calibrated_geometry",
        success_protocol_sha256="fixture-protocol",episodes=[entry])))
    return path,raw


def test_public_state_serialization_has_no_pose_truth_channel():
    raw=raw_episode()
    encoded=encode_observation(raw["observations"],NativeCubeModelConfig(image_size=32))
    assert encoded["state"].shape==(5,STATE_DIM)
    assert encoded["rgb"].dtype==torch.uint8
    raw["observations"]["object_position_m"]=torch.zeros(5,3)
    with pytest.raises(ValueError,match="forbidden"):
        encode_observation(raw["observations"],NativeCubeModelConfig(image_size=32))


@pytest.mark.parametrize("policy",["random_exploration","scripted_controller"])
def test_random_or_scripted_data_cannot_be_promoted_to_BC(tmp_path,policy):
    path,_=manifest(tmp_path,policy=policy)
    with pytest.raises(ValueError,match="Random/scripted"):
        SuccessfulEpisodes(path,"train",cfg=NativeCubeModelConfig(image_size=32))


def test_unmarked_exploration_has_no_BC_fallback(tmp_path):
    path,_=manifest(tmp_path,policy="random_exploration",eligible=False)
    with pytest.raises(ValueError,match="No admissible"):
        SuccessfulEpisodes(path,"train",cfg=NativeCubeModelConfig(image_size=32))


def test_failed_release_evidence_is_rejected(tmp_path):
    path,_=manifest(tmp_path,stable=False)
    with pytest.raises(ValueError,match="stable post-withdrawal"):
        SuccessfulEpisodes(path,"train",cfg=NativeCubeModelConfig(image_size=32))


def test_native_ACT_padding_and_DP_temporal_alignment(tmp_path):
    path,raw=manifest(tmp_path)
    cfg=NativeCubeModelConfig(image_size=32)
    act=SuccessfulEpisodes(path,"train",family="act",horizon=3,cfg=cfg)
    final=act[3]
    assert final["is_pad"].tolist()==[False,True,True]
    torch.testing.assert_close(final["action"][0],raw["actions"][3])
    dp=SuccessfulEpisodes(path,"train",family="dp",horizon=4,cfg=cfg)
    item=dp[2]
    assert item["obs"]["fixed_rgb"].shape==(2,3,32,32)
    torch.testing.assert_close(item["action"][1],raw["actions"][2])
    assert item["obs"]["fixed_rgb"][0,0,0,0]==pytest.approx(1/255)


def test_pi05_incomplete_action_chunks_are_not_training_origins(tmp_path):
    path,_=manifest(tmp_path)
    data=SuccessfulEpisodes(path,"train",family="pi05",horizon=3,cfg=NativeCubeModelConfig(image_size=32))
    assert len(data)==2 and not data[1]["is_pad"].any()


def test_pi05_preserves_real_distinct_views_and_masks_only_missing_third():
    rgb=np.zeros((2,3,512,512),np.uint8);rgb[1]=123
    out=NativeCubePi05Inputs()(dict(rgb=rgb,state=np.zeros(96,np.float32)))
    assert out["image"]["base_0_rgb"].max()==0
    assert out["image"]["left_wrist_0_rgb"].min()==123
    assert out["image_mask"]["base_0_rgb"] and out["image_mask"]["left_wrist_0_rgb"]
    assert not out["image_mask"]["right_wrist_0_rgb"]
    with pytest.raises(ValueError):PadActionsAfterStateTokenization()(out)
