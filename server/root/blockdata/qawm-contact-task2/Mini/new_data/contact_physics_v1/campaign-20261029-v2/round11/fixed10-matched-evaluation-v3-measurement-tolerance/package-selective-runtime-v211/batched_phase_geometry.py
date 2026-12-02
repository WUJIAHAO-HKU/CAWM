"""Compute the unchanged private geometry audit over all retained tick states.

Only the independent audit is batched. This module is not a world model,
controller, training label generator or success detector.
"""
from types import SimpleNamespace
import numpy as np
import torch

def evaluate(model,cad,frames,half_side_m,support,support_top_z_m,rotation,triangle_box_audit):
    raw=[row['actual_post_state_for_completed_calls'] for row in frames]
    # The SDK reference first obtains an FP32 NumPy object position. Preserve
    # that scalar-arithmetic behavior; tensor geometry still converts to FP64.
    positions=np.asarray([row['object_position_m'] for row in raw],dtype=np.float32)
    quaternions=np.asarray([row['object_quaternion_wxyz'] for row in raw],dtype=np.float64)
    origins=np.asarray([row['finger_body_positions_m'] for row in raw],dtype=np.float64)
    orientations=np.asarray([row['finger_body_quaternions_wxyz'] for row in raw],dtype=np.float64)
    rotations=np.stack([np.stack([rotation(q) for q in pair]) for pair in orientations])
    tips=np.stack([np.stack([origins[b,i]+rotations[b,i]@model.cad.datums[i] for i in range(2)]) for b in range(len(raw))])
    state=SimpleNamespace(object_position_m=torch.tensor(positions,dtype=torch.float64),
        object_quaternion_wxyz=torch.tensor(quaternions,dtype=torch.float64),
        finger_tip_m=torch.tensor(tips,dtype=torch.float64),finger_rotation_m=torch.tensor(rotations,dtype=torch.float64))
    with torch.no_grad():gaps,_,_=model._finger_contact(state)
    gaps=gaps.numpy();result=[]
    for index,row in enumerate(frames):
        p=positions[index];q=quaternions[index];rot=rotations[index];origin=origins[index]
        original=[];Rq=rotation(q)
        for mesh in cad['colliders']:
            finger=0 if mesh['body_path'].endswith('panda_leftfinger') else 1
            vertices=np.asarray(mesh['local_vertices_m'])@rot[finger].T+origin[finger]
            local=(vertices-p)@Rq
            audit=triangle_box_audit(local[np.asarray(mesh['triangles'])]*1e6,half_side_m*1e6)
            original.append(dict(path=mesh['collider_path'],clear=audit['clear'],
                intersecting_triangles=audit['intersecting_triangles'],center_inside=audit['object_center_inside_collider']))
        extent=half_side_m*np.abs(Rq[2]).sum()
        support_gap=float(p[2]-support_top_z_m-extent)
        footprint=half_side_m*np.abs(Rq[:2]).sum(1)
        inside=bool(np.all(np.abs(p[:2]-np.asarray(support['center_m'])[:2])+footprint<=support['size_m']/2))
        result.append(dict(row,actual_outer_CAD_gap_m=gaps[index].tolist(),original_mesh_surface_intersection=original,
            support_plane_gap_m=support_gap,object_fully_inside_support_footprint=inside))
    return result
