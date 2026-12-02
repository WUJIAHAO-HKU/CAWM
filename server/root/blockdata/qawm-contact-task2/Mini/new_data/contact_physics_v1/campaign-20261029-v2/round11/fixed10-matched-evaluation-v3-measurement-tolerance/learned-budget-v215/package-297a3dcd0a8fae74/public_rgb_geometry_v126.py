"""Shared current-RGB geometry only; no teacher or task action generator."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import cv2

def _saturated_gold_component(image):
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV)
    h, s, v = hsv.transpose(2, 0, 1)
    mask = (h >= 10) & (h <= 45) & (s >= 145) & (v >= 15) & (v <= 230)
    labels, n = ndimage.label(mask)
    if not n:
        raise ValueError('Saturated gold object is not visible')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == sizes.argmax()
    yy, xx = np.nonzero(mask)
    if len(xx) < 48:
        raise ValueError('Insufficient visible saturated gold pixels')
    points = np.c_[xx + 0.5, yy + 0.5]
    hull = ConvexHull(points)
    return dict(mask=mask, polygon=points[hull.vertices], center=points.mean(0), pixels=len(xx))
from public_rgb_pose_fit_v126 import PoseFitConfig, _gold_component, _triangulate_centers, project_corners

class RGBGeometry:

    def __init__(self, side):
        self.side = side
        self.rotation = np.eye(3)
        self.position = None
        self.goal = None
        self.last_command = None
        self.missing = 0
        self.cfg = PoseFitConfig(minimum_convexity=0.65, minimum_pixels=48, maximum_aspect=3.5)

    def observe(self, o, carry=False, allow_support_plane_fallback=False):
        images = o['rgb'][0].transpose(0, 2, 3, 1)
        K = o['intrinsic'][0]
        T = o['camera_to_world'][0]
        command = o['commanded_position_m'][0].astype(float)
        r, g, b = images[0].astype(float).transpose(2, 0, 1)
        mask = (g > r * 1.25) & (b > r * 1.25) & (g > 70) & (b > 70) & (np.abs(g - b) < 100)
        labels, n = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        if self.goal is None and n and (sizes.max() >= 12):
            yy, xx = np.nonzero(labels == sizes.argmax())
            pixel = np.c_[xx + 0.5, yy + 0.5, np.ones(len(xx))]
            rays = (T[0, :3, :3] @ (np.linalg.inv(K[0]) @ pixel.T)).T
            plane = float(o['support_plane_z_m'][0, 0]) + 1.5e-07
            depth = (plane - T[0, 2, 3]) / rays[:, 2]
            pts = T[0, :3, 3] + depth[:, None] * rays
            if (depth > 0).all() and np.isfinite(pts).all():
                self.goal = np.r_[(pts[:, :2].min(0) + pts[:, :2].max(0)) / 2, plane - 1.5e-07 + self.side / 2]
        receipt = {}
        try:
            components = [_saturated_gold_component(image) for image in images]
            initial, triangulation = _triangulate_centers(components, K, T, self.cfg)
            boxes = np.stack([np.r_[v['polygon'].min(0), v['polygon'].max(0)] for v in components])
            rotation0 = Rotation.from_matrix(self.rotation).as_rotvec()

            def residual(x):
                position = initial + x[:3] * self.side
                rot = Rotation.from_rotvec(x[3:]).as_matrix()
                px, depth = project_corners(position, rot, K, T, self.side)
                if depth.min() <= 1e-07:
                    return np.full(8, 10000.0)
                projected = np.concatenate((px.min(1), px.max(1)), 1)
                return (projected - boxes).ravel()
            fit = least_squares(residual, np.r_[np.zeros(3), rotation0], max_nfev=35, ftol=1e-05, xtol=1e-05, gtol=1e-05, bounds=(np.r_[[-2.0] * 3, [-np.pi] * 3], np.r_[[2.0] * 3, [np.pi] * 3]))
            position = initial + fit.x[:3] * self.side
            if not np.isfinite(position).all() or np.sqrt(np.mean(fit.fun ** 2)) > 6:
                raise ValueError('RGB box-fit residual unavailable')
            self.position = position
            self.rotation = Rotation.from_rotvec(fit.x[3:]).as_matrix()
            self.missing = 0
            receipt.update(measured=True, box_RMS_px=float(np.sqrt(np.mean(fit.fun ** 2))), triangulation=triangulation)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            self.missing += 1
            receipt.update(measured=False, reason=str(error), missing_frames=self.missing)
            fallback = False
            if allow_support_plane_fallback:
                try:
                    component = _saturated_gold_component(images[0])
                    pixel = np.r_[component['center'], 1.0]
                    ray = T[0, :3, :3] @ np.linalg.solve(K[0], pixel)
                    plane = float(o['support_plane_z_m'][0, 0]) + self.side * 0.5
                    depth = (plane - T[0, 2, 3]) / ray[2]
                    candidate = T[0, :3, 3] + depth * ray
                    if depth > 0 and np.isfinite(candidate).all():
                        self.position = candidate
                        self.missing = 0
                        fallback = True
                        receipt.update(measured=True, source='fixed_RGB_gold_centroid_plus_declared_support_plane', support_plane_assumption=True, valid_only_during_ungrasped_approach=True)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    pass
            if not fallback:
                if self.position is None or self.missing > 12:
                    raise RuntimeError('RGB object unavailable:' + str(error)) from error
                if carry and self.last_command is not None:
                    self.position = self.position + command - self.last_command
        self.last_command = command.copy()
        if self.goal is None:
            raise RuntimeError('Target marker has not been observed in RGB')
        return (self.position.copy(), self.goal.copy(), receipt)
