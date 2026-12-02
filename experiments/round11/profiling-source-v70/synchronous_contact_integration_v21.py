"""Advance object and gripper from the SAME contact-geometry time level.

The original integrator moved the gripper first, solved velocities against that
future geometry, then moved the object. With tapered fingers the final position
projection could cancel a valid sticking lift. This retains every force,
friction/residual solve and constraint, and synchronizes the two integrations.
"""
from pathlib import Path
import hashlib,inspect,textwrap

def install(physics):
    for cls in type(physics).__mro__:
        if cls.__dict__.get('_synchronous_contact_integration_v21',False):return dict(already_installed=True)
    owner=None;source=None
    for cls in type(physics).__mro__:
        fn=cls.__dict__.get('step')
        if fn is None:continue
        try:text=textwrap.dedent(inspect.getsource(fn))
        except (OSError,TypeError):continue
        if 'old_fingers=state.finger_tip_m' in text and 'for _ in range(count):' in text:
            owner=cls;source=text;break
    if owner is None:raise RuntimeError('Original complete microstep integrator not found')
    if getattr(owner,'_synchronous_contact_integration_v21',False):return dict(already_installed=True)
    anchor='''        old_fingers=state.finger_tip_m
        state=self._project_positions(self._actuator_step(state,action,dt))
        state=replace(state,finger_velocity_m_s=(state.finger_tip_m-old_fingers)/dt)'''
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        previous=state
        free=self._actuator_step(previous,action,dt)
        # Contact geometry remains at t; targets and commanded velocities are
        # those for this interval. Neither body has been integrated yet.
        state=replace(previous,commanded_position_m=free.commanded_position_m,
            commanded_yaw_rad=free.commanded_yaw_rad,commanded_aperture_m=free.commanded_aperture_m,
            finger_velocity_m_s=(free.finger_tip_m-previous.finger_tip_m)/dt,
            finger_angular_velocity_rad_s=free.finger_angular_velocity_rad_s,
            finger_rotation_reference_m=free.finger_rotation_reference_m,yaw_reference_rad=free.yaw_reference_rad)
        state=self._project_positions(state)
        state=replace(state,finger_velocity_m_s=(free.finger_tip_m-previous.finger_tip_m)/dt)''')
    anchor='        state=self._velocity_solve(state,dt,attraction)'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'''
        live=self.last_contact_solution_live
        raw_boundary=state.finger_velocity_m_s+torch.cross(state.finger_angular_velocity_rad_s,
            state.object_position_m[:,None]+live['lever_m'][:,:2]-state.finger_tip_m,dim=-1)
        correction=((live['boundary_v'][:,:2]-raw_boundary)*self._position_context['axes']).sum(-1).mean(-1)
        free_q_velocity=(free.finger_joint_position_m-previous.finger_joint_position_m).mean(-1)/dt
        end_q=state.finger_joint_position_m+(free_q_velocity+correction)[:,None]*dt
        end_q=torch.maximum(self._position_context['lo'],torch.minimum(self._position_context['hi'],end_q))''')
    anchor='''        state=self._project_positions(state)
        state=replace(state,object_yaw_rad=_yaw(state.object_quaternion_wxyz))'''
    assert source.count(anchor)==1
    source=source.replace(anchor,'''        state=replace(state,hand_position_m=free.hand_position_m,finger_rotation_m=free.finger_rotation_m,
            finger_joint_position_m=end_q,finger_tip_m=self._position_declared_tip(free,end_q))
        state=self._project_positions(state)
        state=replace(state,object_yaw_rad=_yaw(state.object_quaternion_wxyz))''')
    original=owner.__dict__['step'];namespace=dict(original.__globals__)
    exec(compile(source,'<qawm-synchronous-contact-integration-v21>','exec'),namespace)
    owner.step=namespace['step'];owner._synchronous_contact_integration_v21=True
    return dict(schema='qawm-synchronous-contact-microstep-v21',all_force_and_residual_terms_retained=True,
        object_and_gripper_geometry_evaluated_at_same_start_time=True,actual_contact_joint_velocity_integrated=True,
        force_speed_and_final_feasibility_bounds_unchanged=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
