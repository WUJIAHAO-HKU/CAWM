"""Offline public-RGB pose check; never changes current actor or stop monitor."""
from pathlib import Path
import json
import math
import os
import sys
import time
import traceback
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
P = S / 'package-resilient-transport-v147'
sys.path.insert(0, str(P))
import public_rgb_pose_fit_v126 as fitter
from public_rgb_geometry_v126 import _saturated_gold_component


def saturated(image, config):
    component = _saturated_gold_component(image)
    hull = ConvexHull(component['polygon'])
    component['convexity'] = min(1., component['pixels'] / (hull.volume + .5 * hull.area + 1))
    if component['convexity'] < config.minimum_convexity:
        raise ValueError('Saturated component does not meet original convexity gate')
    return component


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


if __name__ == '__main__':
    fitter._gold_component = saturated
    cases = [
        ('M0-transport-contactgate-v142-development-H10', 32),
        ('M0-transport-contactgate-v142-development-H10', 35),
        ('M0-resilient-transport-v147-development-H10', 67),
        ('M0-resilient-transport-v147-development-H10', 79),
        ('M0-resilient-transport-v147-development-H10', 81),
    ]
    output = dict(pid=os.getpid(), epoch=time.time(), phase='running',
                  actor_or_monitor_modified=False, formal_SR=None, rows=[])
    for job, frame in cases:
        E = S / 'jobs' / job / 'seed2026112101'
        public = torch.load(E / ('public-observation-%03d.pt' % frame),
                            map_location='cpu', weights_only=True)
        arrays = public['rgb'][0].numpy().transpose(0, 2, 3, 1)
        images = dict(zip(('fixed_detail', 'wrist'), arrays))
        started = time.perf_counter()
        fitted = fitter.fit_cube_pose(
            images, public['intrinsic'][0].numpy(), public['camera_to_world'][0].numpy(),
            50e-6, config=fitter.PoseFitConfig(
                starts=4, max_nfev=50, minimum_convexity=.65,
                minimum_pixels=48, maximum_aspect=3.5, minimum_visible_corners=3))
        row = dict(job=job, frame=frame, fit_wall_s=time.perf_counter() - started,
                   accepted=fitted['accepted'], reason=fitted['reason'], metrics=fitted['metrics'])
        # Independent reference is read after the public-only fit has finished.
        private = json.loads((E / 'native/2026112101' /
                              ('private-control-%03d.json' % frame)).read_text())
        q = np.asarray(private['object_quaternion_wxyz'])
        actual = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
        row['independent_reference_gap_um'] = private['support_gap_m'] * 1e6
        if fitted['accepted']:
            row['orientation_error_deg'] = math.degrees(
                fitter.quotient_rotation_distance(fitted['rotation_matrix'], actual))
            position = fitted['position_m']
            row['position_error_um'] = float(np.linalg.norm(position - private['object_position_m']) * 1e6)
            row['RGB_bottom_gap_um'] = float((position[2] -
                float(public['support_plane_z_m'][0, 0]) -
                np.abs(fitted['rotation_matrix'][2]).sum() * 25e-6) * 1e6)
            row['quaternion_wxyz'] = fitted['quaternion_wxyz']
        output['rows'].append(row)
        output['epoch'] = time.time()
        (F / 'SATURATED_SILHOUETTE_AUDIT_V150.json').write_text(json.dumps(output, default=serial, indent=2))
        print(json.dumps(row, default=serial), flush=True)
    output['phase'] = 'complete'
    (F / 'SATURATED_SILHOUETTE_AUDIT_V150.json').write_text(json.dumps(output, default=serial, indent=2))
