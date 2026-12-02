"""Double-precision Franka kinematics from the baked Mini joint anchors."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics


def transform(position, quaternion):
    matrix = np.eye(4)
    q = [*quaternion.GetImaginary(), quaternion.GetReal()]
    matrix[:3, :3] = Rotation.from_quat(q).as_matrix()
    matrix[:3, 3] = position
    return matrix


class NeedleKinematics:
    def __init__(self, asset, units_per_m):
        stage = Usd.Stage.Open(str(asset))
        by_name = {p.GetName(): UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
        self.chain = []
        names = [f'panda_joint{i}' for i in range(1, 8)] + [
            'panda_hand_joint', 'force_sensor_joint', 'panda_fingertip_centered_joint']
        for name in names:
            joint = by_name[name]
            a = transform(np.asarray(joint.GetLocalPos0Attr().Get()) / units_per_m,
                          joint.GetLocalRot0Attr().Get())
            b = transform(np.asarray(joint.GetLocalPos1Attr().Get()) / units_per_m,
                          joint.GetLocalRot1Attr().Get())
            self.chain.append((a, np.linalg.inv(b)))

    def forward(self, joints):
        pose = np.eye(4)
        axes, origins = [], []
        for i, (a, b_inverse) in enumerate(self.chain):
            pose = pose @ a
            if i < 7:
                origins.append(pose[:3, 3].copy())
                axes.append(pose[:3, 2].copy())
                angle = joints[i]
                c, s = np.cos(angle), np.sin(angle)
                turn = np.array([[c, -s, 0., 0.], [s, c, 0., 0.],
                                 [0., 0., 1., 0.], [0., 0., 0., 1.]])
                pose = pose @ turn
            pose = pose @ b_inverse
        jacobian = np.zeros((6, 7))
        jacobian[:3] = np.cross(axes, pose[:3, 3] - np.asarray(origins)).T
        jacobian[3:] = np.asarray(axes).T
        return pose, jacobian

    def solve(self, joints, position_m, quaternion_wxyz, robot_scale, limits):
        joints = np.asarray(joints, dtype=np.float64).copy()
        desired_rotation = Rotation.from_quat(np.roll(quaternion_wxyz, -1)).as_matrix()
        for _ in range(4):
            pose, jacobian = self.forward(joints)
            error = np.r_[(position_m - pose[:3, 3]) / robot_scale,
                          Rotation.from_matrix(desired_rotation @ pose[:3, :3].T).as_rotvec()]
            jacobian[:3] /= robot_scale
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .002**2 * np.eye(6), error)
            joints = np.clip(joints + np.clip(delta, -.01, .01), limits[:, 0], limits[:, 1])
            if np.linalg.norm(error) < 1e-10:
                break
        return joints
