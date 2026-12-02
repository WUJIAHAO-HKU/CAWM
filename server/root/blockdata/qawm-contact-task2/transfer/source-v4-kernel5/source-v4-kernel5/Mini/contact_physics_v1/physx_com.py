"""Normalize local COM positions from rigid-body and articulation PhysX views."""
import numpy as np


def local_com_position(coms, body_index=None):
    """Return the COM position from supported PhysX view tensor layouts."""
    if hasattr(coms, 'detach'):
        coms = coms.detach().cpu().numpy()
    values = np.asarray(coms)
    if values.ndim == 1:
        if body_index not in (None, 0):
            raise IndexError('Rigid-body COM view has only body index 0')
        pose = values
    elif values.ndim == 2:
        index = 0 if body_index is None else body_index
        pose = values[index]
    elif values.ndim == 3:
        index = 0 if body_index is None else body_index
        pose = values[0, index]
    else:
        raise ValueError(f'Unsupported PhysX COM view shape: {values.shape}')
    if pose.ndim != 1 or pose.size < 3 or not np.isfinite(pose[:3]).all():
        raise ValueError('PhysX COM pose must contain three finite position values')
    return np.asarray(pose[:3], dtype=float)


def contact_point_samples(points, separations, units_per_meter):
    """Flatten PhysX contact samples to aligned point/gap vectors in meters."""
    if not np.isfinite(units_per_meter) or units_per_meter <= 0:
        raise ValueError('units_per_meter must be finite and positive')
    if hasattr(points, 'detach'):
        points = points.detach().cpu().numpy()
    if hasattr(separations, 'detach'):
        separations = separations.detach().cpu().numpy()
    point_values = np.asarray(points, dtype=float).reshape(-1, 3) / units_per_meter
    gaps = np.asarray(separations, dtype=float).reshape(-1) / units_per_meter
    if len(gaps) != len(point_values):
        raise ValueError('PhysX contact points and separations must align')
    if not np.isfinite(point_values).all() or not np.isfinite(gaps).all():
        raise ValueError('PhysX contact samples must be finite')
    return point_values, gaps
