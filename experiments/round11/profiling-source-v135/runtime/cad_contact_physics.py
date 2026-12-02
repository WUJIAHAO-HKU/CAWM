"""CAD contact predictor with bounded2finger and exactfloor normal blocks."""
from cad_needle_physics import CADNeedleCubePhysics as BaseCAD,NeedlePhysicalState
from contact_block_qp_solver import BlockContactCubePhysics
import torch
import torch.nn.functional as F

class CADNeedleCubePhysics(BaseCAD):
    _velocity_solve=BlockContactCubePhysics._velocity_solve

    def _contacts(self,state):
        gap,normal,lever,boundary=super()._contacts(state)
        jaw=F.normalize(state.finger_tip_m[:,1]-state.finger_tip_m[:,0],dim=-1,eps=1e-12)
        line=F.normalize(lever[:,1]-lever[:,0],dim=-1,eps=1e-12)
        alignment=(jaw*line).sum(-1,keepdim=True)
        incompatible=((boundary[:,1]-boundary[:,0])*line).sum(-1,keepdim=True)
        spacing=(state.finger_tip_m[:,1]-state.finger_tip_m[:,0]).norm(dim=-1,keepdim=True)
        compression=spacing>state.commanded_aperture_m+self.cfg.finger_command_tip_offset_m
        touching=(gap[:,:2]<=self.cfg.contact_skin_m).all(-1,keepdim=True)
        react=touching&compression&(incompatible<0)&(alignment.abs()>.01)
        safe=torch.where(alignment.abs()>.01,alignment,torch.ones_like(alignment))
        correction=torch.where(react,incompatible/safe,torch.zeros_like(incompatible))*jaw
        # Post-contact joint velocity, not finite-displacement average across
        # gap closure. Opening and tangential/yaw hand velocities are retained.
        fingers=boundary[:,:2]+torch.stack((correction/2,-correction/2),1)
        boundary=torch.cat((fingers,boundary[:,2:]),1)
        return gap,normal,lever,boundary

    def step(self,state,action,local_impulse=None):
        # Entire-control conservative swept bound. This deliberately permits
        # false-positive fine modes; it cannot cross a possible near contact by
        # selecting coarse steps solely from the current gap.
        complete=self._complete(state)
        gap,_,_=self._finger_contact(complete)
        c=self.cfg;dt=c.dt_s
        command_translation=action[:,:3].norm(dim=-1)*c.max_translation_speed_m_s*dt
        servo_travel=torch.full_like(command_translation,50e-6*dt)
        hand_lever=(state.finger_tip_m-state.hand_position_m[:,None]).norm(dim=-1).amax(1)+self.maximum_cad_radius_m
        yaw_travel=action[:,3].abs()*c.max_yaw_speed_rad_s*dt*hand_lever
        object_travel=state.object_velocity_m_s.norm(dim=-1)*dt+.5*c.gravity_m_s2*dt*dt
        measured_tip_travel=state.finger_velocity_m_s.norm(dim=-1).amax(1)*dt
        rotation_travel=(2*3**.5*c.cube_half_side_m)*torch.minimum(
            torch.ones_like(object_travel),state.object_angular_velocity_rad_s.norm(dim=-1)*dt)
        bound=command_translation+servo_travel+yaw_travel+object_travel+measured_tip_travel+rotation_travel
        fine=bool((gap.amin(1)-bound<=c.contact_gate_m).any())
        self.last_step_diagnostic=dict(mode='near500us' if fine else 'far10ms',
            maximum_substep_s=.0005 if fine else .01,swept_bound_m=bound.detach().tolist(),
            initial_finger_gap_m=gap.detach().tolist(),scope='numerical transition diagnostic, not policy latency')
        original=self.cfg
        # Regime selection is discrete; all states/actions inside the selected
        # integration path retain AD. One model instance is not thread-shared.
        from dataclasses import replace
        self.cfg=replace(c,physics_max_substep_s=.0005 if fine else .01)
        try:return super().step(state,action,local_impulse)
        finally:self.cfg=original

    def _project_positions(self,state):
        c=self.cfg
        for _ in range(c.contact_position_iterations):
            gaps,outward,_=self._gaps_complete(state)
            # Strict-active correction and its denominator use the same mask.
            # At exact contact choose inactive/identity, a valid one-sided
            # subgradient; never amplify the Jacobian by zero-valued corners.
            if bool((gaps>=0).all()):return state
            previous_position=state.object_position_m
            previous_fingers=state.finger_tip_m
            penetration=torch.where(gaps[:,:2]<0,-gaps[:,:2],torch.zeros_like(gaps[:,:2]))
            opposed=(outward[:,0]*outward[:,1]).sum(-1,keepdim=True)<-.8
            pinch=opposed&(penetration>0).all(-1,keepdim=True)
            from dataclasses import replace
            state=replace(state,finger_tip_m=state.finger_tip_m+outward*penetration[...,None]*pinch[...,None])
            gaps,normal,_,_=self._contacts(state)
            penetration=torch.where(gaps<0,-gaps,torch.zeros_like(gaps))
            count=(penetration>0).to(gaps.dtype).sum(-1,keepdim=True).clamp_min(1)
            state=replace(state,object_position_m=state.object_position_m+(normal*penetration[...,None]).sum(1)/count)
            if torch.equal(state.object_position_m,previous_position) and torch.equal(state.finger_tip_m,previous_fingers):break
        return state
