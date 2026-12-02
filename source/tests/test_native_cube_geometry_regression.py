"""Geometry regressions use synthetic camera/image measurements, not policy truth."""
from dataclasses import replace
import numpy as np
import pytest
import torch

from Mini.contact_physics_v1.native_model.adapter import _camera_transform
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig,PublicObservation
from Mini.contact_physics_v1.native_model.model import (
    NativeCubeQAWMContact,_triangulate,_keypoint_pixels,
    _rotation6d_to_quaternion,_quaternion_to_matrix,project_cube_corners)

torch.set_num_threads(1)


def cameras(focal=500.,centre=256.):
    k=torch.tensor([[focal,0.,centre],[0.,focal,centre],[0.,0.,1.]]).repeat(1,2,1,1)
    t=torch.eye(4).repeat(1,2,1,1)
    t[0,0,0,3]=-.0005
    t[0,1,0,3]=.0005
    return k,t


def pixels_for(point,k,t):
    camera=point[:,None]-t[:,:,None,:3,3]
    p=torch.einsum("bvij,bvkj->bvki",k,camera)
    return p[...,:2]/p[...,2:3]


def test_optical_lookat_is_right_down_forward_and_handles_vertical():
    t=_camera_transform([0.,0.,0.],[0.,1.,0.])
    np.testing.assert_allclose(t[:3,0],[1.,0.,0.],atol=1e-7)
    np.testing.assert_allclose(t[:3,1],[0.,0.,-1.],atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(t[:3,:3]),1.,atol=1e-7)
    vertical=_camera_transform([0.,0.,.001],[0.,0.,0.])
    np.testing.assert_allclose(vertical[:3,:3].T@vertical[:3,:3],np.eye(3),atol=1e-7)
    with pytest.raises(ValueError):
        _camera_transform([0.,0.,0.],[0.,0.,0.])


def test_valid_stereo_reconstructs_point_and_reprojects():
    k,t=cameras()
    point=torch.tensor([[[.0001,.00015,.002]]])
    p,e,d=_triangulate(pixels_for(point,k,t),k,t,return_diagnostics=True)
    torch.testing.assert_close(p,point,atol=1e-9,rtol=1e-5)
    assert d["valid"].all() and d["reprojection_px"].max()<1e-3
    assert torch.isfinite(e).all()


def test_parallel_rays_cannot_receive_geometry_confidence():
    k,t=cameras()
    t[:,:,2,3]=.001
    p,e,d=_triangulate(torch.full((1,2,1,2),256.),k,t,return_diagnostics=True)
    assert not d["valid"].any()
    assert torch.isinf(e).all()
    assert torch.exp(-e/1e-4).max()==0


def test_behind_camera_intersection_is_rejected():
    k,t=cameras()
    point=torch.tensor([[[0.,0.,-.002]]])
    _,e,d=_triangulate(pixels_for(point,k,t),k,t,return_diagnostics=True)
    assert (d["depth_m"]<0).all()
    assert not d["valid"].any() and torch.isinf(e).all()


def test_cross_view_mismatch_fails_reprojection():
    k,t=cameras()
    pixel=pixels_for(torch.tensor([[[0.,0.,.002]]]),k,t)
    pixel[:,1,:,1]+=40.
    _,e,d=_triangulate(pixel,k,t,return_diagnostics=True)
    assert d["reprojection_px"].item()>3.
    assert not d["valid"].any() and torch.isinf(e).all()


def test_one_flat_view_is_not_hidden_by_other_sharp_view():
    heat=torch.zeros(1,2,1,8,8)
    heat[0,0,0,3,4]=30.
    _,confidence=_keypoint_pixels(heat,64)
    assert confidence.item()<.01


def test_rotation_parameterization_and_predicted_corner_projection():
    q=_rotation6d_to_quaternion(torch.tensor([[0.,1.,0.,-1.,0.,0.]]))
    expected=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
    torch.testing.assert_close(_quaternion_to_matrix(q),expected,atol=1e-6,rtol=1e-6)
    k,t=cameras()
    corners,depth=project_cube_corners(torch.tensor([[0.,0.,.002]]),q,k,t,25e-6)
    assert corners.shape==(1,2,8,2) and (depth>0).all()
    assert torch.isfinite(corners).all()


def small_observation():
    k,t=cameras(20.,16.)
    z=lambda *shape:torch.zeros(1,*shape)
    return PublicObservation.from_dict(dict(rgb=torch.zeros(1,2,3,32,32,dtype=torch.uint8),
        intrinsic=k,camera_to_world=t,finger_tip_m=z(2,3),hand_position_m=z(3),
        hand_yaw_rad=z(1),joint_position_rad=z(7),joint_velocity_rad_s=z(7),
        finger_joint_position_m=z(2),finger_joint_velocity_m_s=z(2),commanded_position_m=z(3),
        commanded_yaw_rad=z(1),commanded_aperture_m=torch.full((1,1),60e-6),previous_action=z(5),
        support_plane_z_m=z(1),support_center_xy_m=z(2),support_half_width_m=torch.full((1,1),175e-6),
        tabletop_plane_z_m=torch.full((1,1),-350e-6),time_remaining=torch.ones(1,1)),32)


def valid_public_belief(model):
    """An explicit calibrated image fixture, not simulator-provided object pose."""
    heat=torch.full((1,2,2,32,32),-30.)
    heat[:,0,:,16,20]=30.;heat[:,1,:,16,10]=30.
    model.vision.forward=lambda rgb:(torch.zeros(1,2,512),heat)
    observation=small_observation()
    observation.support_plane_z_m.fill_(.001975)
    observation.finger_tip_m[0]=torch.tensor([[-.00015,0.,.002],[.00015,0.,.002]])
    observation.commanded_aperture_m.fill_(.0003)
    return model.observe(observation)


def test_invalid_new_geometry_retains_history_with_decay_and_no_truth_fallback():
    model=NativeCubeQAWMContact(replace(NativeCubeModelConfig(),image_size=32)).eval()
    heat=torch.full((1,2,2,32,32),-30.)
    heat[:,0,:,16,20]=30.;heat[:,1,:,16,10]=30.
    model.vision.forward=lambda rgb:(torch.zeros(1,2,512),heat)
    first=model.observe(small_observation())
    assert first.geometry_valid.all()
    # Marker is on the surface; desired object centre has a +half-side offset.
    assert abs((first.goal_position_m-first.physical.object_position_m)[0,2].item()-25e-6)<1e-8
    bad=heat.clone().flip(1)
    model.vision.forward=lambda rgb:(torch.zeros(1,2,512),bad)
    second=model.observe(small_observation(),first)
    torch.testing.assert_close(second.physical.object_position_m,first.physical.object_position_m)
    torch.testing.assert_close(second.goal_position_m,first.goal_position_m)
    torch.testing.assert_close(second.object_confidence,first.object_confidence*.8)
    assert not second.geometry_valid.any()
    assert second.geometry_uncertainty_m.gt(first.geometry_uncertainty_m).all()
    assert not bool(model.orientation_qualified)


def test_physics_only_dynamics_ignore_learned_contact_head():
    model=NativeCubeQAWMContact(replace(NativeCubeModelConfig(),image_size=32)).eval()
    b=valid_public_belief(model)
    with torch.no_grad():
        model.contact_head.bias.fill_(-30.)
        a=model.imagine(b,torch.zeros(1,2,5),mode="physics_only")
        model.contact_head.bias.fill_(30.)
        c=model.imagine(b,torch.zeros(1,2,5),mode="physics_only")
    torch.testing.assert_close(a.object_position_m,c.object_position_m)
    torch.testing.assert_close(a.object_velocity_m_s,c.object_velocity_m_s)


def test_learned_transition_has_trainable_motion_and_no_contact_solver_call():
    model=NativeCubeQAWMContact(replace(NativeCubeModelConfig(),image_size=32)).eval()
    b=valid_public_belief(model)
    def forbidden(*args,**kwargs):
        raise AssertionError("pure learned transition called contact solver")
    model.physics.step=forbidden
    p=model.imagine(b,torch.zeros(1,1,5),mode="learned_transition")
    loss=p.object_position_m.sum()
    loss.backward()
    assert model.learned_transition_head[-1].bias.grad[:3].abs().sum()>0


@pytest.mark.parametrize("seed",[0,9,20261029])
@pytest.mark.parametrize("horizon",[1,3,5,10])
@pytest.mark.parametrize("valid_geometry",[False,True])
def test_hybrid_multistep_backward_has_finite_gradients(seed,horizon,valid_geometry):
    """Training-path regression; these synthetic targets are not a dataset."""
    torch.manual_seed(seed)
    model=NativeCubeQAWMContact(replace(NativeCubeModelConfig(),image_size=32))
    observation=small_observation()
    if valid_geometry:
        belief=valid_public_belief(model)
    else:
        belief=model.observe(observation)
    assert bool(belief.geometry_valid.all())==valid_geometry
    if not valid_geometry:
        # A finite placeholder is not a physical training state.  Refuse the
        # world path, while keeping the posterior/perception path trainable.
        with pytest.raises(ValueError,match="valid measured or historical"):
            model.imagine(belief,torch.zeros(1,horizon,5),mode="hybrid")
        loss=belief.visual_features.square().mean()+belief.hidden.square().mean()
        loss.backward()
        gradients=[p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum()>0 for g in gradients)
        return
    prediction=model.imagine(belief,torch.zeros(1,horizon,5),mode="hybrid")
    loss=prediction.reward.square().mean()+prediction.event_probability.square().mean()
    loss=loss+prediction.object_position_m.square().mean()/1e-6
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum()>0 for g in gradients)


def test_legacy_total_counter_does_not_imply_world_training():
    model=NativeCubeQAWMContact(replace(NativeCubeModelConfig(),image_size=32))
    state=model.state_dict()
    state["optimizer_steps"]=torch.tensor(120)
    del state["perception_optimizer_steps"]
    del state["world_optimizer_steps"]
    model.load_state_dict(state)
    assert model.optimizer_steps.item()==120
    assert model.perception_optimizer_steps.item()==0
    assert model.world_optimizer_steps.item()==0
