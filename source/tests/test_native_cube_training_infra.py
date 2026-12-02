"""Synthetic CPU fixtures exercise infrastructure; these are not task results."""
from pathlib import Path
import hashlib
import json

import pytest
import torch
from torch import nn

from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig, PublicObservation
from Mini.contact_physics_v1.native_model.data import NativeEpisodeDataset, validate_shard
from Mini.contact_physics_v1.native_model.model import NativeCubeQAWMContact
from Mini.contact_physics_v1.native_model.quantization import QATLinear, QATGRUCell, FrozenQDQLinear, prepare_qat, freeze_observers, convert_to_qdq_reference
from Mini.contact_physics_v1.native_model.training import sequence_loss, _qualification


def fixture_episode(length=15, image_size=32):
    dims={"finger_tip_m":(2,3),"hand_position_m":(3,),"hand_yaw_rad":(1,),
          "joint_position_rad":(7,),"joint_velocity_rad_s":(7,),"finger_joint_position_m":(2,),
          "finger_joint_velocity_m_s":(2,),"commanded_position_m":(3,),"commanded_yaw_rad":(1,),
          "commanded_aperture_m":(1,),"previous_action":(5,),"support_plane_z_m":(1,),
          "support_center_xy_m":(2,),"support_half_width_m":(1,),"tabletop_plane_z_m":(1,),"time_remaining":(1,)}
    obs={k:torch.zeros(length,*s) for k,s in dims.items()}
    obs.update(rgb=torch.zeros(length,2,3,image_size,image_size,dtype=torch.uint8),
               intrinsic=torch.eye(3).repeat(length,2,1,1),camera_to_world=torch.eye(4).repeat(length,2,1,1))
    return dict(observations=obs,actions=torch.zeros(length-1,5),rewards=torch.zeros(length-1,1),
                labels={"keypoints_xy_px":torch.full((length,2,2,2),12.),
                        "keypoints_visible":torch.ones(length,2,2)})


def manifest_fixture(tmp_path, policies=("random_exploration","learned_policy"),groups=("a","b")):
    entries=[]
    for i,split in enumerate(["train","prediction_holdout"]):
        path=tmp_path/f"ep{i}.pt";torch.save(fixture_episode(),path)
        entries.append(dict(episode_id=f"fixture{i}",reset_group=groups[i],split=split,
            shard=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            collection_policy=policies[i],annotation_source="rgb_visible_annotation"))
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(dict(schema="qawm-native-rgb-episodes-v1",
        information_condition="public_rgb_robot_calibrated_geometry",episodes=entries)))
    return path


def test_native_dataset_alignment_and_complete_sequence(tmp_path):
    path=manifest_fixture(tmp_path)
    dataset=NativeEpisodeDataset(path,"train",horizon=10,burn_in=3,image_size=32)
    assert len(dataset)==2
    sample=dataset[0]
    assert sample["observations"]["rgb"].shape==(14,2,3,32,32)
    assert sample["actions"].shape==(13,5)
    assert sample["labels"]["keypoints_xy_px"].shape==(14,2,2,2)


def test_dataset_rejects_diagnostic_demonstrations(tmp_path):
    path=manifest_fixture(tmp_path,policies=("scripted_review","learned_policy"))
    with pytest.raises(ValueError,match="Diagnostic/scripted"):
        NativeEpisodeDataset(path,"train",image_size=32)


def test_dataset_rejects_group_leakage_and_truth_targets(tmp_path):
    path=manifest_fixture(tmp_path,groups=("same","same"))
    with pytest.raises(ValueError,match="leakage"):
        NativeEpisodeDataset(path,"train",image_size=32)
    raw=fixture_episode();raw["labels"]["object_position_m"]=torch.zeros(15,3)
    with pytest.raises(ValueError,match="privileged"):
        validate_shard(raw,32)


def test_shard_rejects_action_memory_mismatch():
    raw=fixture_episode();raw["actions"][0,0]=1
    with pytest.raises(ValueError,match="memory"):
        validate_shard(raw,32)


def test_perception_backward_uses_rgb_annotations_only():
    torch.set_num_threads(1)
    model=NativeCubeQAWMContact(NativeCubeModelConfig(image_size=32))
    raw=fixture_episode()
    batch={"observations":{k:v[None] for k,v in raw["observations"].items()},
           "actions":raw["actions"][None],"rewards":raw["rewards"][None],
           "labels":{k:v[None] for k,v in raw["labels"].items()}}
    def forbidden(*a,**k):raise AssertionError("perception stage entered dynamics")
    model.imagine=forbidden
    loss,metrics=sequence_loss(model,batch,burn_in=3,horizon=10,device="cpu",stage="perception")
    loss.backward()
    assert torch.isfinite(loss)
    assert model.vision.keypoints.weight.grad is not None
    assert metrics["metric/visible_point_count"]==60
    assert not bool(model.scene_qualified)
    assert int(model.optimizer_steps)==0


def test_protocol_requires_real_camera_audit_but_perception_not_physics(tmp_path):
    p=tmp_path/"protocol.json"
    p.write_text(json.dumps(dict(training_authorized=True,target_marker_camera_qualified=True,scene_physics_qualified=False)))
    _qualification(p,"perception")
    with pytest.raises(RuntimeError,match="physics"):_qualification(p,"world")


def test_selective_qat_trains_and_converts_to_explicit_reference():
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.graph=nn.Sequential(nn.Linear(8,4),nn.ReLU(),nn.Linear(4,2));self.physics=nn.Linear(2,2)
        def forward(self,x):return self.graph(x)
    torch.manual_seed(4)
    model=prepare_qat(Model())
    assert isinstance(model.graph[0],QATLinear)
    assert isinstance(model.physics,nn.Linear)
    x=torch.randn(16,8)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    before=model.graph[0].weight.detach().clone()
    model(x).square().mean().backward();optimizer.step()
    assert not torch.equal(before,model.graph[0].weight)
    freeze_observers(model)
    expected=model.eval()(x).detach()
    converted=convert_to_qdq_reference(model)
    assert isinstance(converted.graph[0],FrozenQDQLinear)
    assert converted.graph[0].weight_int8.dtype==torch.int8
    assert converted._qat_metadata["deployment_int8_engine"] is False
    torch.testing.assert_close(converted(x),expected,atol=1e-6,rtol=1e-5)


def test_bounded_perception_entry_records_real_updates_without_promotion(tmp_path):
    from dataclasses import asdict
    from Mini.contact_physics_v1.native_model.training import main
    torch.set_num_threads(1)
    manifest=manifest_fixture(tmp_path)
    protocol=tmp_path/"protocol.json"
    protocol.write_text(json.dumps(dict(training_authorized=True,target_marker_camera_qualified=True,scene_physics_qualified=False)))
    cfg=NativeCubeModelConfig(image_size=32)
    initial=tmp_path/"init.pt"
    torch.save({"config":asdict(cfg),"state_dict":NativeCubeQAWMContact(cfg).state_dict()},initial)
    output=tmp_path/"fit-test-only"
    main(["--manifest",str(manifest),"--protocol",str(protocol),"--output",str(output),
          "--checkpoint",str(initial),"--stage","perception","--device","cpu",
          "--max-steps","2","--max-seconds","15","--batch-size","1"])
    report=json.loads((output/"fit_report.json").read_text())
    assert report["actual_optimizer_updates"]==2
    assert report['actual_perception_optimizer_updates']==2
    assert report['actual_world_optimizer_updates']==0
    assert report["qualified_for_control"] is False
    assert report["prediction_holdout"]["10"]["visible_point_count"]>0
    checkpoint=torch.load(output/"checkpoint.pt",weights_only=True)
    assert int(checkpoint["state_dict"]["optimizer_steps"])==2
    assert int(checkpoint['state_dict']['perception_optimizer_steps'])==2
    assert int(checkpoint['state_dict']['world_optimizer_steps'])==0
    assert not bool(checkpoint["state_dict"]["scene_qualified"])


def test_gru_decomposition_matches_float_then_qdq_conversion():
    from torch.ao.quantization import FakeQuantize
    torch.manual_seed(9)
    cell=nn.GRUCell(7,5)
    qat=QATGRUCell(cell)
    x,h=torch.randn(3,7),torch.randn(3,5)
    for module in qat.modules():
        if isinstance(module,FakeQuantize):module.disable_fake_quant()
    torch.testing.assert_close(qat(x,h),cell(x,h),atol=2e-7,rtol=1e-6)
    for module in qat.modules():
        if isinstance(module,FakeQuantize):module.enable_fake_quant()
    qat(x,h).square().mean().backward()
    assert cell.weight_ih.grad is not None
    freeze_observers(qat)
    expected=qat(x,h).detach()
    converted=convert_to_qdq_reference(qat)
    torch.testing.assert_close(converted(x,h),expected,atol=1e-6,rtol=1e-5)


def test_native_qat_checkpoint_reconstructs_observer_shapes():
    from dataclasses import asdict
    from Mini.contact_physics_v1.native_model.training import restore_checkpoint_model
    model=prepare_qat(NativeCubeQAWMContact(NativeCubeModelConfig(image_size=32)))
    for module in model.modules():
        if isinstance(module,QATLinear):module(torch.randn(2,module.in_features))
    freeze_observers(model)
    saved={"config":asdict(model.cfg),"state_dict":model.state_dict(),
           "fit_report":{"quantization":model._qat_metadata}}
    restored=restore_checkpoint_model(saved)
    assert isinstance(restored.imagination,QATGRUCell)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name],value)


def test_missing_initial_geometry_keeps_visual_warmup_and_reports_world_coverage():
    from Mini.contact_physics_v1.native_model.training import sequence_loss
    model=NativeCubeQAWMContact(NativeCubeModelConfig(image_size=32))
    raw=fixture_episode()
    batch={key:({name:value[None] for name,value in values.items()} if isinstance(values,dict)
        else values[None]) for key,values in raw.items()}
    loss,components=sequence_loss(model,batch,burn_in=3,horizon=3,device='cpu',stage='world')
    assert torch.isfinite(loss)
    assert components['metric/world_window_count']==1
    assert components['metric/world_valid_window_count']==0
    assert 'reward' not in components
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.vision.parameters())
