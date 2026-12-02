"""Numerical mechanics regressions, independent of Isaac and RGB fixtures."""
from dataclasses import replace
import math
import pytest
import torch
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from Mini.contact_physics_v1.native_model.physics import (
    CubePhysics, PhysicalState, quaternion_matrix, _project_friction_cone)

torch.set_num_threads(1)


def state(position=(0.,0.,1e-3), velocity=(0.,0.,0.), fingers=None):
    z=lambda *shape:torch.zeros(1,*shape,dtype=torch.float64)
    if fingers is None:fingers=[[1e-3,0.,1e-3],[2e-3,0.,1e-3]]
    return PhysicalState(torch.tensor([position],dtype=torch.float64),
        torch.tensor([velocity],dtype=torch.float64),z(1),torch.tensor([fingers],dtype=torch.float64),
        z(2,3),z(3),z(1),torch.tensor([[60e-6]],dtype=torch.float64),
        torch.tensor([[-1.]],dtype=torch.float64),z(2),torch.ones(1,1,dtype=torch.float64),
        torch.tensor([[-1.]],dtype=torch.float64),z(3))


def config(**kwargs):
    return replace(NativeCubeModelConfig(),finger_adhesion_peak_n=0.,table_adhesion_peak_n=0.,**kwargs)


def action():return torch.zeros(1,5,dtype=torch.float64)


@pytest.mark.parametrize('vx',[100e-6,-100e-6])
def test_static_finger_separation_does_not_accelerate_and_approach_is_stopped(vx):
    c=config(dt_s=1e-6,gravity_m_s2=0.,finger_friction=0.)
    s=state(position=(27.4e-6,0.,1e-3),velocity=(vx,0.,0.),
            fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
    out,_=CubePhysics(c).step(s,action())
    if vx>0:assert out.object_velocity_m_s[0,0].item()==pytest.approx(vx,rel=1e-6,abs=1e-12)
    else:assert out.object_velocity_m_s[0,0].item()>=-1e-10
    assert CubePhysics(c).gaps_and_normals(out)[0].min()>=-1e-10


def test_static_support_does_not_tunnel_under_control_period_gravity():
    c=config()
    s=state(position=(0.,0.,25e-6))
    s=replace(s,support_plane_z_m=torch.zeros(1,1,dtype=torch.float64))
    for _ in range(5):s,_=CubePhysics(c).step(s,action())
    assert s.object_position_m[0,2].item()==pytest.approx(25e-6,abs=1e-10)
    assert abs(s.object_velocity_m_s[0,2].item())<1e-7
    assert s.object_angular_velocity_rad_s.norm()<1e-6


def test_free_fall_velocity_and_substep_convergence():
    s=state(position=(0.,0.,.1))
    outputs=[]
    for h in [.01,.005,.0025]:
        c=config(dt_s=.02,physics_max_substep_s=h)
        out,_=CubePhysics(c).step(s,action())
        assert out.object_velocity_m_s[0,2].item()==pytest.approx(-9.81*.02,abs=1e-12)
        outputs.append(abs(out.object_position_m[0,2].item()-(.1-.5*9.81*.02**2)))
    assert outputs[2]<outputs[1]<outputs[0]


def test_quaternion_advances_and_preserves_norm_in_free_flight():
    c=config(dt_s=.1,gravity_m_s2=0.)
    s=replace(state(),object_angular_velocity_rad_s=torch.tensor([[1.,2.,3.]],dtype=torch.float64))
    out,_=CubePhysics(c).step(s,action())
    assert out.object_quaternion_wxyz.norm().item()==pytest.approx(1.,abs=1e-12)
    assert (out.object_quaternion_wxyz[:,1:].abs()>0).all()
    assert out.object_angular_velocity_rad_s.tolist()==s.object_angular_velocity_rad_s.tolist()
    assert out.object_yaw_rad.abs().item()>.1


def test_tilted_cube_support_uses_rotated_vertices_not_yaw_height():
    c=config(dt_s=1e-4,gravity_m_s2=0.)
    q=torch.tensor([[math.cos(math.pi/8),math.sin(math.pi/8),0.,0.]],dtype=torch.float64)
    s=replace(state(position=(0.,0.,25e-6)),object_quaternion_wxyz=q,
              support_plane_z_m=torch.zeros(1,1,dtype=torch.float64))
    out,_=CubePhysics(c).step(s,action())
    gap=CubePhysics(c).gaps_and_normals(out)[0][0,2]
    assert gap.item()>=-1e-10
    assert out.object_position_m[0,2].item()>=math.sqrt(2)*25e-6-1e-10


def test_joint_pinch_stalls_fingers_instead_of_leaving_infeasible_overlap():
    c=config(dt_s=.01,gravity_m_s2=0.)
    s=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    a=action();a[:,4]=-1
    out,_=CubePhysics(c).step(s,a)
    assert CubePhysics(c).gaps_and_normals(out)[0][0,:2].min()>=-1e-10
    assert (out.finger_tip_m[:,1]-out.finger_tip_m[:,0]).norm().item()>=55e-6-1e-10
    assert out.commanded_aperture_m.item()<s.commanded_aperture_m.item()


def test_two_finger_friction_reduces_gravitational_slip():
    s=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    s=replace(s,commanded_aperture_m=torch.tensor([[52.5e-6]],dtype=torch.float64))
    outputs=[]
    for mu in [0.,.8]:
        c=config(dt_s=.001,physics_max_substep_s=.001,finger_friction=mu,contact_solver_iterations=80)
        out,_=CubePhysics(c).step(s,action())
        outputs.append(abs(out.object_velocity_m_s[0,2].item()))
    assert outputs[1]<outputs[0]*.25


def test_coulomb_cone_projection_and_static_energy_nonincrease():
    torch.manual_seed(5)
    j=torch.randn(100,3,dtype=torch.float64)
    n=torch.zeros_like(j);n[:,0]=1
    mu=torch.full((100,1),.6,dtype=torch.float64)
    projected=_project_friction_cone(j,n,mu)
    jn=(projected*n).sum(-1,keepdim=True)
    assert jn.min()>=-1e-12
    assert ((projected-jn*n).norm(dim=-1,keepdim=True)<=mu*jn+1e-12).all()
    c=config(dt_s=1e-4,gravity_m_s2=0.)
    s=state(position=(27.5e-6,0.,1e-3),velocity=(-100e-6,40e-6,0.),
            fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
    out,_=CubePhysics(c).step(s,action())
    inertia=c.mass_kg*(2*c.cube_half_side_m)**2/6
    before=.5*c.mass_kg*s.object_velocity_m_s.square().sum()
    after=.5*c.mass_kg*out.object_velocity_m_s.square().sum()+.5*inertia*out.object_angular_velocity_rad_s.square().sum()
    assert after<=before*(1+1e-8)


def test_residual_is_local_bounded_and_disabled_away_from_contact():
    c=config(dt_s=.001,gravity_m_s2=0.)
    impulse=torch.ones(1,3,3,dtype=torch.float64)*1e-3
    out,used=CubePhysics(c).step(state(),action(),impulse)
    assert used.abs().max()==0
    assert out.object_velocity_m_s.abs().max()==0
    s=state(position=(27.5e-6,0.,1e-3),fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
    out,used=CubePhysics(c).step(s,action(),impulse)
    cap=c.mass_kg*c.residual_delta_v_cap_m_s
    assert used.norm(dim=-1).max()<=math.sqrt(3)*cap*(1+1e-8)
    assert CubePhysics(c).gaps_and_normals(out)[0].min()>=-1e-10


def test_actuator_does_not_equate_command_aperture_and_observed_spacing():
    c=config()
    s=state(fingers=[[-30e-6,0.,1e-3],[30e-6,0.,1e-3]])
    s=replace(s,commanded_aperture_m=torch.tensor([[52.5e-6]],dtype=torch.float64))
    out=CubePhysics(c).actuator_step(s,action())
    torch.testing.assert_close(out.finger_tip_m,s.finger_tip_m)


def test_optional_rigid_state_batch_helpers_and_fp16_rejection():
    s=state()
    assert s.repeat_interleave(3).object_quaternion_wxyz is None
    out,_=CubePhysics(config()).step(s,action())
    assert out.repeat_interleave(3).object_quaternion_wxyz.shape==(3,4)
    assert out.detach().object_angular_velocity_rad_s.shape==(1,3)
    with pytest.raises(ValueError,match='FP32'):
        CubePhysics(config()).step(replace(s,object_position_m=s.object_position_m.half()),action())


def test_finite_range_attraction_switches_off_outside_range():
    c=replace(config(dt_s=1e-5,gravity_m_s2=0.),finger_adhesion_peak_n=4e-9)
    speeds=[]
    for gap in [.25e-6,.75e-6]:
        s=state(position=(27.5e-6+gap,0.,1e-3),
                fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
        s=replace(s,contact_probability=torch.tensor([[1.,0.,0.]],dtype=torch.float64))
        out,_=CubePhysics(c).step(s,action())
        speeds.append(out.object_velocity_m_s[0,0].item())
    assert speeds[0]<0
    assert speeds[1]==pytest.approx(0.,abs=1e-12)


def test_off_center_contact_residual_generates_rotation():
    c=config(dt_s=1e-3,gravity_m_s2=0.)
    s=state(position=(27.5e-6,0.,1e-3),
            fingers=[[0.,10e-6,1e-3],[60e-6,10e-6,1e-3]])
    impulse=torch.zeros(1,3,3,dtype=torch.float64)
    impulse[:,0,0]=c.mass_kg*c.residual_delta_v_cap_m_s
    out,_=CubePhysics(c).step(s,action(),impulse)
    assert out.object_angular_velocity_rad_s[0,2].abs().item()>1e-3
    assert out.object_yaw_rad.abs().item()>1e-6


def test_residual_backpropagation_is_finite():
    c=config(dt_s=1e-3,gravity_m_s2=0.)
    s=state(position=(27.5e-6,0.,1e-3),
            fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
    raw=torch.full((1,3,3),.1,dtype=torch.float64,requires_grad=True)
    impulse=raw*(c.mass_kg*c.residual_delta_v_cap_m_s)
    out,_=CubePhysics(c).step(s,action(),impulse)
    loss=(out.object_position_m/c.position_scale_m).square().sum()
    loss=loss+(out.object_velocity_m_s/c.velocity_scale_m_s).square().sum()
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert raw.grad.abs().sum()>0


def test_default_long_control_period_retains_feasible_antipodal_grasp():
    c=config()
    s=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    s=replace(s,commanded_aperture_m=torch.tensor([[52.5e-6]],dtype=torch.float64))
    initial=s.object_position_m.clone()
    for _ in range(5):s,_=CubePhysics(c).step(s,action())
    assert (s.object_position_m-initial).norm().item()<.1e-6
    assert s.object_velocity_m_s.norm().item()<1e-7


def test_opening_fingers_release_dry_grasp_and_force_limit_is_respected():
    initial=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    initial=replace(initial,commanded_aperture_m=torch.tensor([[52.5e-6]],dtype=torch.float64))
    a=action();a[:,4]=1
    opened,_=CubePhysics(config()).step(initial,a)
    assert opened.object_position_m[0,2]<initial.object_position_m[0,2]-10e-6
    weak,_=CubePhysics(config(finger_max_force_n=1e-12)).step(initial,action())
    assert weak.object_position_m[0,2]<initial.object_position_m[0,2]-10e-6


def test_merely_touching_with_zero_squeeze_does_not_create_a_dry_grasp():
    c=config()
    initial=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    initial=replace(initial,commanded_aperture_m=torch.tensor([[55e-6]],dtype=torch.float64))
    out,_=CubePhysics(c).step(initial,action())
    assert out.object_position_m[0,2]<initial.object_position_m[0,2]-10e-6
    # Increasing the maximum actuator force alone cannot invent preload.
    stronger,_=CubePhysics(config(finger_max_force_n=3e-3)).step(initial,action())
    torch.testing.assert_close(out.object_position_m,stronger.object_position_m)


def test_zero_stiffness_cannot_hold_and_opened_grasp_does_not_follow_hand():
    initial=state(fingers=[[-27.5e-6,0.,1e-3],[27.5e-6,0.,1e-3]])
    initial=replace(initial,commanded_aperture_m=torch.tensor([[52.5e-6]],dtype=torch.float64))
    no_load,_=CubePhysics(config(finger_closure_stiffness_n_m=0.)).step(initial,action())
    assert no_load.object_position_m[0,2]<initial.object_position_m[0,2]-10e-6
    a=action();a[:,4]=1;a[:,2]=1
    opened,_=CubePhysics(config()).step(initial,a)
    assert opened.finger_tip_m[0,:,2].mean()>initial.finger_tip_m[0,:,2].mean()
    assert opened.object_position_m[0,2]<initial.object_position_m[0,2]-10e-6


@pytest.mark.parametrize('seed',[0,9,20261029])
@pytest.mark.parametrize('horizon',[1,3,5,10])
def test_fp32_multistep_physics_has_finite_nonzero_gradients(seed,horizon):
    """Controlled mechanics fixture, never simulator-pose training targets."""
    torch.manual_seed(seed)
    c=config(gravity_m_s2=0.)
    original=state(position=(27.5e-6,0.,1e-3),
                   fingers=[[0.,0.,1e-3],[60e-6,0.,1e-3]])
    s=PhysicalState(**{k:None if getattr(original,k) is None else getattr(original,k).float()
                       for k in original.__dataclass_fields__})
    position=s.object_position_m.clone().requires_grad_()
    velocity=s.object_velocity_m_s.clone().requires_grad_()
    quaternion=torch.tensor([[1.,0.,0.,0.]],requires_grad=True)
    omega=torch.zeros(1,3,requires_grad=True)
    s=replace(s,object_position_m=position,object_velocity_m_s=velocity,
              object_quaternion_wxyz=quaternion,object_angular_velocity_rad_s=omega)
    residual=(.05+.1*torch.rand(1,3,3)).requires_grad_()
    impulse=residual*c.mass_kg*c.residual_delta_v_cap_m_s
    for _ in range(horizon):s,_=CubePhysics(c).step(s,action().float(),impulse)
    loss=(s.object_position_m/c.position_scale_m).square().mean()
    loss=loss+(s.object_velocity_m_s/c.velocity_scale_m_s).square().mean()
    loss=loss+s.object_quaternion_wxyz[:,1:].square().mean()
    loss.backward()
    for variable in [position,velocity,quaternion,omega,residual]:
        assert variable.grad is not None and torch.isfinite(variable.grad).all()
    assert residual.grad.abs().sum()>0


@pytest.mark.parametrize('horizon',[3,10])
def test_symmetric_support_adhesion_has_no_single_corner_torque(horizon):
    """A uniform floor load cannot select an arbitrary cube vertex."""
    c=NativeCubeModelConfig()
    original=state(position=(0.,0.,25e-6),
                   fingers=[[-150e-6,0.,25e-6],[150e-6,0.,25e-6]])
    s=PhysicalState(**{k:None if getattr(original,k) is None else getattr(original,k).float()
                       for k in original.__dataclass_fields__})
    q=torch.tensor([[1.,0.,0.,0.]],requires_grad=True)
    probability=torch.full((1,3),.5,requires_grad=True)
    residual=torch.zeros(1,3,3,requires_grad=True)
    s=replace(s,object_quaternion_wxyz=q,contact_probability=probability,
              support_plane_z_m=torch.zeros(1,1))
    for _ in range(horizon):s,_=CubePhysics(c).step(s,action().float(),residual*1e-14)
    torch.testing.assert_close(s.object_position_m,torch.tensor([[0.,0.,25e-6]]),atol=1e-10,rtol=1e-6)
    assert s.object_angular_velocity_rad_s.norm()<1e-7
    loss=s.object_position_m.square().sum()/1e-6+s.object_quaternion_wxyz[:,3].sum()
    loss.backward()
    for parameter in [q,probability,residual]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert q.grad.abs().sum()>0
