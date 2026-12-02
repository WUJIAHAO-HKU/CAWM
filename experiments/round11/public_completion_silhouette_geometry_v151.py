"""Public-only geometry candidate for the shared completion monitor.

Fits full projected cube outlines rather than eight bounding-box extrema.
This module never chooses task actions, uses simulator state, assumes support
contact, carries an old pose, or changes a success/observation threshold.
"""
import types
import numpy as np
from scipy.spatial import ConvexHull
import public_rgb_pose_fit_v126 as reference
from public_rgb_geometry_v126 import _saturated_gold_component


def saturated_component(image, config):
    component = _saturated_gold_component(image)
    hull = ConvexHull(component['polygon'])
    component['convexity'] = min(1., component['pixels'] / (hull.volume + .5 * hull.area + 1))
    if component['convexity'] < config.minimum_convexity:
        raise ValueError('Saturated object component is not sufficiently convex')
    return component


fit = types.FunctionType(reference.fit_cube_pose.__code__,
                         dict(reference.fit_cube_pose.__globals__, _gold_component=saturated_component),
                         'fit_saturated_cube_pose', reference.fit_cube_pose.__defaults__)
fit.__kwdefaults__ = reference.fit_cube_pose.__kwdefaults__


class SilhouetteRGBGeometry:
    def __init__(self, side):
        self.side = side
        self.rotation = np.eye(3)
        self.position = None
        self.goal = None
        self.config = reference.PoseFitConfig(
            starts=4, max_nfev=50, minimum_convexity=.65, minimum_pixels=48,
            maximum_aspect=3.5, minimum_visible_corners=3)

    def observe(self, observation, carry=False, allow_support_plane_fallback=False):
        if carry or allow_support_plane_fallback:
            raise ValueError('Completion requires a fresh unconstrained dual-view visual measurement')
        arrays = observation['rgb'][0].transpose(0, 2, 3, 1)
        result = fit(dict(zip(('fixed_detail', 'wrist'), arrays)),
                     observation['intrinsic'][0], observation['camera_to_world'][0], self.side,
                     config=self.config, previous_rotation=self.rotation)
        if not result['accepted']:
            raise ValueError('Fresh dual-view outline fit rejected: ' + result['reason'])
        if self.goal is None:
            raise ValueError('The separate RGB marker must define the target')
        self.position = result['position_m']
        self.rotation = result['rotation_matrix']
        receipt = dict(measured=True, source='dual_RGB_full_saturated_outline_fit_v151',
                       metrics=result['metrics'], support_contact_assumed=False,
                       current_observation_only=True, carried_pose=False,
                       original_support_XY_clearance_lift_and_time_thresholds_retained=True)
        return self.position.copy(), self.goal.copy(), receipt
