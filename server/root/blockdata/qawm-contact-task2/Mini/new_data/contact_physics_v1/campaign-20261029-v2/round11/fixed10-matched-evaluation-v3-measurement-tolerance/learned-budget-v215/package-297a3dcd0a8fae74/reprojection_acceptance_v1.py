"""Versioned pixel-error tolerance; recompute validity using the original solver."""
from pathlib import Path
import hashlib,math

def install(max_reprojection_px):
    limit=float(max_reprojection_px)
    if not math.isfinite(limit) or not 0<limit<=32:raise ValueError('Explicit finite pixel tolerance required')
    import pixel_geometry,full_model,support_consistent_rgb_geometry_v1 as support
    reference=pixel_geometry.triangulate_pixels
    if getattr(reference,'_explicit_reprojection_profile',None) is not None:raise RuntimeError('Fresh process required for another observation profile')
    def triangulate(pixel,intrinsic,camera_to_world,*,min_parallax_deg=1.,max_reprojection_px=limit,return_diagnostics=False):
        return reference(pixel,intrinsic,camera_to_world,min_parallax_deg=min_parallax_deg,
            max_reprojection_px=max_reprojection_px,return_diagnostics=return_diagnostics)
    triangulate._explicit_reprojection_profile=limit
    pixel_geometry.triangulate_pixels=triangulate
    full_model._triangulate=triangulate
    support_reference=support.support_consistent_point
    def support_point(point,pixel,intrinsic,camera_to_world,diag,observation,half_side_m,max_reprojection_px=limit):
        return support_reference(point,pixel,intrinsic,camera_to_world,diag,observation,half_side_m,
            max_reprojection_px=max_reprojection_px)
    support.support_consistent_point=support_point
    return dict(schema='qawm-explicit-reprojection-acceptance-v1',max_object_reprojection_px=limit,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_coordinate_solver_and_iterations_retained=True,validity_recomputed_by_original_solver=True,
        positive_depth_parallax_conditioning_finiteness_and_visibility_checks_retained=True,
        neural_parameters_or_physics_solver_changed=False,goal_plane_tolerance_changed=False)
