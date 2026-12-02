"""Declared robot CAD and public-telemetry transforms; no object state inputs."""
from pathlib import Path
import hashlib
import json
import numpy as np


def rotation_wxyz(value):
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Invalid declared joint quaternion')
    w,x,y,z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])


def rigid(position, quaternion):
    out = np.eye(4)
    out[:3,:3] = rotation_wxyz(quaternion)
    out[:3,3] = np.asarray(position, dtype=np.float64)
    return out


def axis_rotation(axis, angle):
    n = np.eye(3)['XYZ'.index(axis)]
    cross = np.array([[0.,-n[2],n[1]],[n[2],0.,-n[0]],[-n[1],n[0],0.]])
    return np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross@cross)


class DeclaredNeedleCAD:
    """Forward kinematics from static USD joint anchors, anchored to public tips.

    The two supplied tip datums are robot telemetry, not physical contact points.
    Full needle meshes are transformed relative to those datums. No measured
    simulator object pose/contact point or future observation is accepted.
    """
    bodies = ('/World/Robot/panda_leftfinger','/World/Robot/panda_rightfinger')

    def __init__(self, path):
        path = Path(path)
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.document = json.loads(raw)
        if self.document['units'] != 'local mesh/anchor meters; quaternion wxyz':
            raise ValueError('Explicit declared CAD units required')
        self.joints = self.document['joints']
        self.colliders = self.document['colliders']
        z = float(self.document['needle_metadata']['finger_local_tip_z_m'])
        self.datums = np.array([[0.,2.5e-6,z],[0.,-2.5e-6,z]])
        self.anchors = [(rigid(j['local_pos0_m'],j['local_rot0_wxyz']),
                         np.linalg.inv(rigid(j['local_pos1_m'],j['local_rot1_wxyz'])))
                        for j in self.joints]

    def forward(self, joint_position_rad, finger_joint_position_m):
        q = np.asarray(joint_position_rad, dtype=np.float64)
        f = np.asarray(finger_joint_position_m, dtype=np.float64)
        if q.shape != (7,) or f.shape != (2,) or not np.isfinite(np.r_[q,f]).all():
            raise ValueError('Expected public seven arm and two finger joint values')
        values = {f'panda_joint{i+1}': q[i] for i in range(7)}
        values.update(panda_finger_joint1=f[0],panda_finger_joint2=f[1])
        poses = {}
        pending = list(range(len(self.joints)))
        while pending:
            advanced = []
            for i in pending:
                j = self.joints[i]
                parents = j['body0']
                if parents and parents[0] not in poses:
                    continue
                parent = np.eye(4) if not parents else poses[parents[0]]
                motion = np.eye(4)
                if j['type'] == 'PhysicsRevoluteJoint':
                    motion[:3,:3] = axis_rotation(j['axis'],values[j['name']])
                elif j['type'] == 'PhysicsPrismaticJoint':
                    motion['XYZ'.index(j['axis']),3] = values[j['name']]
                elif j['type'] != 'PhysicsFixedJoint':
                    raise ValueError('Unsupported declared joint type')
                a,b = self.anchors[i]
                poses[j['body1'][0]] = parent@a@motion@b
                advanced.append(i)
            if not advanced:
                raise ValueError('Declared robot joint tree is unresolved')
            pending = [i for i in pending if i not in advanced]
        return poses

    def finger_rotations(self, joint_position_rad, finger_joint_position_m, hand_yaw_rad=None):
        poses = self.forward(joint_position_rad,finger_joint_position_m)
        rotations = np.stack([poses[name][:3,:3] for name in self.bodies])
        if hand_yaw_rad is not None:
            hand = poses['/World/Robot/panda_hand'][:3,:3]
            nominal_yaw = np.arctan2(hand[1,0],hand[0,0])
            delta = float(hand_yaw_rad)-nominal_yaw
            rotations = np.einsum('ij,bjk->bik',axis_rotation('Z',delta),rotations)
        return rotations

    def world_meshes(self, joint_position_rad, finger_joint_position_m,
                     finger_tip_m, hand_yaw_rad=None):
        tips = np.asarray(finger_tip_m,dtype=np.float64)
        if tips.shape != (2,3) or not np.isfinite(tips).all():
            raise ValueError('Expected public two tip datums')
        rotations = self.finger_rotations(joint_position_rad,finger_joint_position_m,hand_yaw_rad)
        result = []
        for collider in self.colliders:
            i = self.bodies.index(collider['body_path'])
            local = np.asarray(collider['local_vertices_m'])-self.datums[i]
            result.append(dict(finger_index=i,path=collider['collider_path'],
                vertices_m=local@rotations[i].T+tips[i],
                triangles=np.asarray(collider['triangles'],dtype=np.int64)))
        return result
