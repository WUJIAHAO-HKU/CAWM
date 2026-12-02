import pytest
import torch
from Mini.contact_physics_v1.native_model import (
    NativeCubeModelConfig, PublicObservation, NativeCubeQAWMContact, GuardedMPPI)
from Mini.contact_physics_v1.native_model.physics import PhysicalState, CubePhysics
from Mini.contact_physics_v1.arm_config import ArmSceneConfig

torch.set_num_threads(1)

def observation():
    B=1
    eye=torch.eye(4).repeat(B,2,1,1).float()
    eye[0,0,:3,3]=torch.tensor([0.,-0.002,0.001])
    eye[0,1,:3,3]=torch.tensor([0.001,-0.001,0.001])
    k=torch.tensor([[500.,0.,256.],[0.,500.,256.],[0.,0.,1.]]).repeat(B,2,1,1)
    z=lambda *shape:torch.zeros(B,*shape)
    raw=dict(rgb=torch.zeros(B,2,3,512,512,dtype=torch.uint8),
        intrinsic=k,camera_to_world=eye,finger_tip_m=z(2,3),
        hand_position_m=z(3),hand_yaw_rad=z(1),joint_position_rad=z(7),
        joint_velocity_rad_s=z(7),finger_joint_position_m=z(2),
        finger_joint_velocity_m_s=z(2),commanded_position_m=z(3),
        commanded_yaw_rad=z(1),commanded_aperture_m=torch.full((B,1),60e-6),
        previous_action=z(5),support_plane_z_m=z(1),
        support_center_xy_m=z(2),support_half_width_m=torch.full((B,1),175e-6),
        tabletop_plane_z_m=torch.full((B,1),-350e-6),
        time_remaining=torch.ones(B,1))
    return raw

def test_public_contract_rejects_truth():
    raw=observation()
    raw["object_position_m"]=torch.zeros(1,3)
    with pytest.raises(ValueError,match="forbidden"):
        PublicObservation.from_dict(raw)

def test_native_config_matches_scene_action_and_cube():
    scene=ArmSceneConfig()
    c=NativeCubeModelConfig()
    assert scene.object_shape=="cube"
    assert c.cube_half_side_m==scene.ball_radius_m
    assert c.dt_s==1/scene.control_hz
    assert c.max_translation_speed_m_s==scene.max_translation_speed_m_s
    assert c.max_aperture_speed_m_s==scene.max_aperture_speed_m_s

def test_untrained_observe_and_imagine_do_not_read_future_rgb():
    # The revised API refuses geometric placeholders: use public calibrated
    # image evidence rather than treating random heatmaps as a physical state.
    from test_native_cube_geometry_regression import valid_public_belief
    model=NativeCubeQAWMContact(NativeCubeModelConfig(image_size=32)).eval()
    belief=valid_public_belief(model)
    def forbidden(*args,**kwargs):
        raise AssertionError("imagination called RGB encoder")
    model.vision.forward=forbidden
    with torch.no_grad():
        pred=model.imagine(belief,torch.zeros(1,2,5))
    assert pred.object_position_m.shape==(1,2,3)
    assert pred.contact_probability.shape==(1,2,3)
    assert pred.event_probability.shape==(1,2,3)
    assert pred.residual_impulse.abs().max()==0

def test_contact_residual_is_gated_and_support_projection():
    c=NativeCubeModelConfig()
    z=lambda *shape:torch.zeros(1,*shape)
    s=PhysicalState(object_position_m=torch.tensor([[0.,0.,20e-6]]),
        object_velocity_m_s=z(3),object_yaw_rad=z(1),
        finger_tip_m=torch.tensor([[[0.001,0.,0.],[0.002,0.,0.]]]),
        finger_velocity_m_s=z(2,3),commanded_position_m=z(3),
        commanded_yaw_rad=z(1),commanded_aperture_m=torch.tensor([[0.001]]),
        support_plane_z_m=z(1),support_center_xy_m=z(2),
        support_half_width_m=torch.tensor([[175e-6]]),
        tabletop_plane_z_m=torch.tensor([[-350e-6]]),
        contact_probability=z(3))
    impulse=torch.ones(1,3,3)*c.mass_kg*c.residual_delta_v_cap_m_s
    out,used=CubePhysics(c).step(s,torch.zeros(1,5),impulse)
    assert used[:,:2].abs().max()==0
    assert out.object_position_m[0,2]>=c.cube_half_side_m

def test_planner_blocks_untrained_model():
    model=NativeCubeQAWMContact().eval()
    belief=model.observe(PublicObservation.from_dict(observation()))
    with pytest.raises(RuntimeError,match="Untrained"):
        GuardedMPPI(model).plan(belief)



def test_adapter_reads_only_rgb_robot_and_fixed_scene_calibration():
    from types import SimpleNamespace
    import numpy as np
    from Mini.contact_physics_v1.native_model import NativeArmObservationAdapter
    class FakeScene:
        cfg=ArmSceneConfig()
        u=1000.
        finger_body_ids=[0,1]
        hand_id=2
        arm_ids=list(range(7))
        finger_ids=[7,8]
        manifest={"needles":{"finger_local_tip_z_m":0.}}
        support_manifest={"center_m":[0.,0.,175e-6]}
        support_top_z_m=350e-6
        tabletop_z_m=0.
        commanded_position_m=np.zeros(3)
        commanded_yaw=0.
        commanded_aperture_m=60e-6
        last_executed_action=np.zeros(5)
        step_count=0
        def __init__(self):
            q=torch.zeros(1,3,4);q[:,:,0]=1
            data=SimpleNamespace(body_pos_w=torch.zeros(1,3,3),body_quat_w=q,
                joint_pos=torch.zeros(1,9),joint_vel=torch.zeros(1,9))
            self.robot=SimpleNamespace(data=data)
            cam=SimpleNamespace(data=SimpleNamespace(intrinsic_matrices=torch.tensor(
                [[[500.,0.,256.],[0.,500.,256.],[0.,0.,1.]]])))
            self.cameras={"fixed_detail":cam,"wrist":cam}
        def render(self):
            self._last_camera_view_poses={
                "fixed_detail":(np.array([.001,-.001,.001]),np.zeros(3)),
                "wrist":(np.array([-.001,-.001,.001]),np.zeros(3))}
            return {name:np.zeros((512,512,3),dtype=np.uint8) for name in self.cameras}
        def diagnostics(self):
            raise AssertionError("adapter must not read simulator truth")
    result=NativeArmObservationAdapter().observe(FakeScene())
    assert result.rgb.shape==(1,2,3,512,512)
    assert not hasattr(result,"object_position_m")
    assert result.camera_to_world.shape==(1,2,4,4)

