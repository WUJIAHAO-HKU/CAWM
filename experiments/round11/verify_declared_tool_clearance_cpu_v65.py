"""Actual CAD/support regression plus independent-row and swept-segment tests."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys,time
import numpy as np
import torch


def main():
    D=Path(__file__).resolve().parent;S=D.parent
    torch.set_num_threads(1)
    plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
    sys.path[:0]=[plan['runtime']['path'],plan['framework']['path']]
    from robot_geometry import DeclaredNeedleCAD
    from declared_tool_static_clearance_v65 import DeclaredToolStaticClearance
    cad=DeclaredNeedleCAD(plan['declared_robot_CAD']['path'])
    bounds_doc=json.loads((D/'DECLARED_FINGER_JOINT_BOUNDS.json').read_text())
    bounds=[[row['lower_m'],row['upper_m']] for row in bounds_doc['declared_finger_bounds']]
    guard=DeclaredToolStaticClearance(cad,finger_bounds_m=bounds)
    public=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101/public-observation-168.pt'
    o=torch.load(public,map_location='cpu',weights_only=True)
    observation=SimpleNamespace(**{k:o[k] for k in ['support_plane_z_m','support_center_xy_m','support_half_width_m','tabletop_plane_z_m']})
    def state(joints):
        poses=cad.forward(np.asarray(joints),o['finger_joint_position_m'][0].numpy())
        tips=[];rot=[]
        for i,body in enumerate(cad.bodies):
            t=poses[body];tips.append(t[:3,:3]@cad.datums[i]+t[:3,3]);rot.append(t[:3,:3])
        return SimpleNamespace(finger_tip_m=torch.tensor(np.asarray(tips))[None].float(),
            finger_rotation_m=torch.tensor(np.asarray(rot))[None].float(),
            finger_joint_position_m=o['finger_joint_position_m'].clone(),
            hand_position_m=torch.tensor(poses['/World/Robot/panda_hand'][:3,3])[None].float())
    def shift(s,xyz):
        delta=torch.tensor(xyz).to(s.finger_tip_m)
        return SimpleNamespace(finger_tip_m=s.finger_tip_m+delta,
            finger_rotation_m=s.finger_rotation_m.clone(),finger_joint_position_m=s.finger_joint_position_m.clone(),
            hand_position_m=s.hand_position_m+delta)
    before=state(o['joint_position_rad'][0].tolist())
    qref=json.loads((D/'ARM_REFERENCE_CPU_REPLAY.json').read_text())['local_IK_replay_final_joints_rad']
    requested=state(qref)
    lo,_,_=guard.bounds_at_state(before)
    gap=float((lo[...,2]-observation.support_plane_z_m).min())
    nominal=shift(before,[0.,0.,5e-6-gap])
    outside=shift(nominal,[2e-3,0.,-20e-6])
    table_gap=float(guard.bounds_at_state(outside)[0][...,2].min()-observation.tabletop_plane_z_m[0,0])
    table_collision=shift(outside,[0.,0.,-table_gap-1e-6])
    rows=[]
    def check(name,a,b,expected):
        valid,audit=guard.interval(a,b,observation,yaw_step_rad=torch.zeros(len(a.finger_tip_m)))
        assert valid.tolist()==expected,(name,valid.tolist(),expected)
        rows.append(dict(name=name,valid=valid.tolist(),minimum_end_clearance_m=audit['minimum_end_clearance_m'].tolist()))
    check('recorded_command169_crosses_support',before,requested,[False])
    check('clear_nominal_gripper_pose',nominal,nominal,[True])
    check('below_support_top_but_outside_its_footprint',outside,outside,[True])
    check('table_collision_even_outside_support',outside,table_collision,[False])
    check('margin_recovery_without_task_action',before,nominal,[True])
    check('further_margin_loss_rejected',nominal,before,[False])
    # Each individual endpoint is outside the obstacle, but the swept hull
    # crosses it. This is a geometric fixture, not an executable robot command.
    left=shift(nominal,[-1e-3,0.,-20e-6]);right=shift(nominal,[1e-3,0.,-20e-6])
    check('left_endpoint_clear',left,left,[True]);check('right_endpoint_clear',right,right,[True])
    check('swept_support_crossing_rejected',left,right,[False])
    def stack(states):
        return SimpleNamespace(**{k:torch.cat([getattr(s,k) for s in states],0) for k in vars(states[0])})
    initial=stack([nominal,before,outside]);final=stack([nominal,requested,outside])
    check('independent_candidate_batch',initial,final,[True,False,True])
    result=dict(schema='qawm-declared-tool-static-clearance-CPU-v65',epoch=time.time(),
        tests=rows,CUDA_started=torch.cuda.is_initialized(),robot_CAD=plan['declared_robot_CAD'],
        known_prismatic_bounds=bounds_doc,clearance_m=guard.clearance,roundoff_m=guard.roundoff,
        original_failing_command169_rejected=True,nominal_geometry_accepted=True,
        outside_support_lower_height_allowed=True,batch_independence_verified=True,
        object_state_used=False,optimizer_updates=0,formal_SR=None,
        source_sha256=hashlib.sha256((D/'declared_tool_static_clearance_v65.py').read_bytes()).hexdigest())
    assert not result['CUDA_started']
    (D/'CPU_PROOF.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
