"""Finite-range synthetic adhesion used only by the native scene diagnostic.

The native Mini scene uses this module as a deliberately small cohesive-zone
proxy. It is not a material calibration: the force is bounded, acts over a
declared range, and is always applied as an equal-and-opposite wrench pair.
"""
import numpy as np


def _rotate_wxyz(quaternion_wxyz, vector):
    """Rotate a vector by a normalized Isaac-style ``wxyz`` quaternion."""
    q = np.asarray(quaternion_wxyz, dtype=float)
    v = np.asarray(vector, dtype=float)
    if q.shape != (4,) or v.shape != (3,) or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError('Quaternion and vector must be finite wxyz/xyz arrays')
    length = float(np.linalg.norm(q))
    if length <= 0.0:
        raise ValueError('Quaternion must have nonzero norm')
    q = q / length
    xyz = q[1:]
    t = 2.0 * np.cross(xyz, v)
    return v + q[0] * t + np.cross(xyz, t)


def oriented_box_surface_gap(point_m, center_m, quaternion_wxyz, half_extent_m,
                             feature_radius_m=0.0):
    """Return signed gap, nearest surface point, and feature-to-box normal.

    A positive gap is a clear separation after subtracting the feature radius;
    a negative gap is an overlap estimate. The nearest point allows the
    cohesive force to start within the declared sub-micrometre range before a
    discrete PhysX contact sample exists.
    """
    point = np.asarray(point_m, dtype=float)
    center = np.asarray(center_m, dtype=float)
    half = float(half_extent_m)
    radius = float(feature_radius_m)
    if point.shape != (3,) or center.shape != (3,) or not np.isfinite(point).all() or not np.isfinite(center).all():
        raise ValueError('Point and center must be finite 3-vectors')
    if half <= 0.0 or radius < 0.0:
        raise ValueError('Half extent must be positive and feature radius nonnegative')
    quaternion = np.asarray(quaternion_wxyz, dtype=float)
    # World-to-box uses the inverse rotation; the output is transformed back
    # with the original quaternion below.
    local = _rotate_wxyz(
        np.array([quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]]),
        point - center)
    clamped = np.clip(local, -half, half)
    delta = local - clamped
    distance = float(np.linalg.norm(delta))
    if distance > 1e-15:
        surface_local = clamped
        normal_local = -delta / distance
        gap = distance - radius
    else:
        distances = half - np.abs(local)
        axis = int(np.argmin(distances))
        side = 1.0 if local[axis] >= 0.0 else -1.0
        surface_local = local.copy()
        surface_local[axis] = side * half
        normal_local = np.zeros(3)
        normal_local[axis] = side
        gap = -float(distances[axis]) - radius
    surface_world = center + _rotate_wxyz(quaternion, surface_local)
    normal_world = _rotate_wxyz(quaternion, normal_local)
    normal_world /= max(float(np.linalg.norm(normal_world)), 1e-15)
    return float(gap), surface_world, normal_world


def finite_adhesion_force(gap_m, normal, peak_force_n, range_m, overlap_tolerance_m=0.):
    """Return attraction magnitude and force on the object.

    ``normal`` points from the other body toward the object. Attraction is
    disabled for geometric overlap so it cannot hide a penetration failure.
    The parameters are declared synthetic values until a pull-off experiment
    provides material-specific calibration.
    """
    if not np.isfinite(gap_m) or not np.isfinite(peak_force_n) or not np.isfinite(range_m) or not np.isfinite(overlap_tolerance_m):
        raise ValueError('Adhesion inputs must be finite')
    normal = np.asarray(normal, dtype=float)
    length = float(np.linalg.norm(normal))
    if normal.shape != (3,) or length <= 0 or peak_force_n < 0 or range_m <= 0 or overlap_tolerance_m < 0:
        raise ValueError('Invalid adhesion normal or parameters')
    if gap_m < -overlap_tolerance_m or gap_m > range_m or peak_force_n == 0:
        return 0.0, np.zeros(3)
    unit = normal / length
    magnitude = float(peak_force_n * (1.0 - np.clip(gap_m,0.,range_m) / range_m) ** 2)
    return magnitude, -magnitude * unit


def pair_adhesion_wrenches(gap_m, contact_point_m, object_center_m, other_center_m,
                           normal, peak_force_n, range_m, overlap_tolerance_m=0.):
    """Balanced world-frame force and torque pair about body centers."""
    _, object_force = finite_adhesion_force(gap_m, normal, peak_force_n, range_m,overlap_tolerance_m)
    point=np.asarray(contact_point_m,dtype=float)
    object_center=np.asarray(object_center_m,dtype=float)
    other_center=np.asarray(other_center_m,dtype=float)
    if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (point,object_center,other_center)):
        raise ValueError('Wrench positions must be finite 3-vectors')
    other_force=-object_force
    return dict(object_force_n=object_force,object_torque_nm=np.cross(point-object_center,object_force),
                other_force_n=other_force,other_torque_nm=np.cross(point-other_center,other_force))
