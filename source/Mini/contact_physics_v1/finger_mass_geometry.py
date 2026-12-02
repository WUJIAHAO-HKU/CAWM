"""Read-only reconstruction of Mini finger inertia from declared geometry.

The source finger's authored inertial model is scaled with its geometry. Each
attached, closed needle mesh is homogeneous steel. This is a declared model,
not measured calibration. It neither edits USD assets nor sets runtime tensors.
"""
from collections import Counter
from pathlib import Path
import hashlib
import numpy as np


def _inertia_check(inertia):
    inertia = np.asarray(inertia, dtype=float)
    if inertia.shape != (3, 3) or not np.isfinite(inertia).all():
        raise ValueError('Expected finite 3x3 inertia')
    scale = max(float(np.max(np.abs(inertia))), np.finfo(float).tiny)
    if not np.allclose(inertia, inertia.T, rtol=1e-10, atol=scale * 1e-12):
        raise ValueError('Inertia must be symmetric')
    eigenvalues = np.linalg.eigvalsh(inertia)
    if eigenvalues[0] <= 0 or eigenvalues[-1] > eigenvalues[:2].sum() + scale * 1e-9:
        raise ValueError('Inertia must be positive definite and satisfy triangle inequalities')
    return inertia, eigenvalues


def triangulate_faces(face_vertex_indices, face_vertex_counts):
    """Fan-triangulate the authored polygon faces, retaining their winding."""
    indices = np.asarray(face_vertex_indices)
    counts = np.asarray(face_vertex_counts)
    if indices.ndim != 1 or counts.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError('Face indices and counts must be integer vectors')
    if np.any(counts < 3) or counts.sum() != len(indices):
        raise ValueError('Invalid polygon face counts')
    result = []
    start = 0
    for count in counts:
        face = indices[start:start + count]
        result.extend((int(face[0]), int(face[i]), int(face[i + 1])) for i in range(1, count - 1))
        start += count
    return np.asarray(result, dtype=np.int64).reshape(-1, 3)


def mesh_mass_properties(vertices_m, triangles, density_kg_m3):
    """Integrate a connected closed oriented triangular surface in body axes.

    Uses signed tetrahedra from a nearby origin. A globally reversed winding is
    accepted; mixed winding, open/nonmanifold surfaces and disconnected shells
    are rejected. Topology checks do not certify absence of self-intersection.
    Separate parts may be composed only after checking volume overlap.
    """
    vertices = np.asarray(vertices_m, dtype=float)
    triangles = np.asarray(triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError('Expected finite Nx3 vertices')
    if triangles.ndim != 2 or triangles.shape[1] != 3 or not np.issubdtype(triangles.dtype, np.integer) or len(triangles) < 4:
        raise ValueError('Expected integer Mx3 triangles')
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError('Triangle index outside vertex array')
    if not np.isfinite(density_kg_m3) or density_kg_m3 <= 0:
        raise ValueError('Density must be positive and finite')
    edges = Counter()
    directed = Counter()
    neighbors = {int(i): set() for i in np.unique(triangles)}
    for face in triangles:
        if len(set(map(int, face))) != 3:
            raise ValueError('Degenerate triangle')
        for a, b in zip(face, np.roll(face, -1)):
            a, b = int(a), int(b)
            edges[tuple(sorted((a, b)))] += 1
            directed[a, b] += 1
            neighbors[a].add(b)
            neighbors[b].add(a)
    if any(count != 2 for count in edges.values()):
        raise ValueError('Mesh must be closed and manifold')
    if any(directed[b, a] != count for (a, b), count in directed.items()):
        raise ValueError('Mesh winding is inconsistent')
    seen = set()
    pending = [next(iter(neighbors))]
    while pending:
        vertex = pending.pop()
        if vertex in seen:
            continue
        seen.add(vertex)
        pending.extend(neighbors[vertex] - seen)
    if len(seen) != len(neighbors):
        raise ValueError('Integrate each connected shell separately')
    origin = vertices[np.array(sorted(seen))].mean(axis=0)
    points = vertices[triangles] - origin
    span = float(np.max(np.ptp(vertices, axis=0)))
    twice_area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    if span <= 0 or np.any(twice_area <= np.finfo(float).eps * span**2):
        raise ValueError('Degenerate geometric triangle')
    signed = np.einsum('ij,ij->i', points[:, 0], np.cross(points[:, 1], points[:, 2])) / 6
    volume_signed = float(signed.sum())
    if abs(volume_signed) <= np.finfo(float).eps * span**3 * len(triangles):
        raise ValueError('Zero or numerically degenerate signed volume')
    winding = 1 if volume_signed > 0 else -1
    volumes = signed * winding
    volume = float(volumes.sum())
    sums = points.sum(axis=1)
    first = np.einsum('i,ij->j', volumes, sums) / 4
    second = np.einsum('i,ijk->jk', volumes, np.einsum('ij,ik->ijk', sums, sums) + np.einsum('nki,nkj->nij', points, points)) / 20
    center_relative = first / volume
    centered_second = second - volume * np.outer(center_relative, center_relative)
    inertia = density_kg_m3 * (np.trace(centered_second) * np.eye(3) - centered_second)
    inertia, eigenvalues = _inertia_check(inertia)
    return dict(mass_kg=float(density_kg_m3 * volume), volume_m3=volume,
                com_m=(origin + center_relative).tolist(), inertia_body_kg_m2=inertia.tolist(),
                inertia_eigenvalues_kg_m2=eigenvalues.tolist(),
                audit=dict(vertices=len(vertices), triangles=len(triangles), boundary_edges=0, nonmanifold_edges=0,
                           connected=True, consistent_winding=True, signed_winding=winding,
                           bounds_m=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
                           self_intersection_checked=False))


def quaternion_xyzw_matrix(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) <= 0:
        raise ValueError('Expected finite nonzero XYZW quaternion')
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def scaled_base_properties(mass_kg, com_m, diagonal_inertia_kg_m2, principal_axes_xyzw, scale):
    """Scale the source finger model with constant density and rotate to body axes."""
    com = np.asarray(com_m, dtype=float)
    diagonal = np.asarray(diagonal_inertia_kg_m2, dtype=float)
    if not np.isfinite(mass_kg) or mass_kg <= 0 or not np.isfinite(scale) or scale <= 0 or com.shape != (3,) or not np.isfinite(com).all() or diagonal.shape != (3,):
        raise ValueError('Invalid base inertial model')
    rotation = quaternion_xyzw_matrix(principal_axes_xyzw)
    inertia, _ = _inertia_check(rotation @ np.diag(diagonal * scale**5) @ rotation.T)
    return dict(mass_kg=float(mass_kg * scale**3), com_m=(com * scale).tolist(), inertia_body_kg_m2=inertia.tolist())


def composite_mass_properties(components):
    """Combine disjoint parts expressed in one body frame with parallel-axis terms."""
    if not components:
        raise ValueError('At least one component is required')
    validated = []
    for part in components:
        mass = float(part['mass_kg'])
        com = np.asarray(part['com_m'], dtype=float)
        inertia, _ = _inertia_check(part['inertia_body_kg_m2'])
        if not np.isfinite(mass) or mass <= 0 or com.shape != (3,) or not np.isfinite(com).all():
            raise ValueError('Invalid component mass or COM')
        validated.append((mass, com, inertia))
    total = sum(part[0] for part in validated)
    center = sum(mass * com for mass, com, _ in validated) / total
    inertia = np.zeros((3, 3))
    for mass, com, component_inertia in validated:
        d = com - center
        inertia += component_inertia + mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    inertia, eigenvalues = _inertia_check(inertia)
    return dict(mass_kg=float(total), com_m=center.tolist(), inertia_body_kg_m2=inertia.tolist(),
                inertia_eigenvalues_kg_m2=eigenvalues.tolist())


def reconstruct_finger_mass_properties(project_root, robot_scale=.0125, steel_density_kg_m3=7800.):
    """Read original source-base parameters and actual runtime needle meshes.

    Requires pxr only when called. Inputs are read-only. Returned values are SI
    in each finger's local body frame and are JSON serializable. Original base
    inertial parameters remain a declared source model; no measured density or
    original-finger mesh reconstruction is implied.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    root = Path(project_root)
    source_path = root / 'Mini/assets/source/franka_mimic.usd'
    runtime_path = root / 'Mini/assets/runtime/franka_mini.usd'
    source, runtime = Usd.Stage.Open(str(source_path)), Usd.Stage.Open(str(runtime_path))
    if source is None or runtime is None:
        raise ValueError('Missing source or runtime robot stage')
    source_length = float(UsdGeom.GetStageMetersPerUnit(source))
    source_mass = float(source.GetMetadata('kilogramsPerUnit') or 1.)
    runtime_length = float(UsdGeom.GetStageMetersPerUnit(runtime))
    cache = UsdGeom.XformCache()
    fingers = {}
    for name in ('panda_leftfinger', 'panda_rightfinger'):
        path = '/panda/' + name
        base_prim = source.GetPrimAtPath(path)
        body = runtime.GetPrimAtPath(path)
        if not base_prim.IsValid() or not body.IsValid():
            raise ValueError('Missing original finger body: ' + name)
        api = UsdPhysics.MassAPI(base_prim)
        q = api.GetPrincipalAxesAttr().Get()
        base = scaled_base_properties(float(api.GetMassAttr().Get()) * source_mass,
            np.array(api.GetCenterOfMassAttr().Get()) * source_length,
            np.array(api.GetDiagonalInertiaAttr().Get()) * source_mass * source_length**2,
            [*q.GetImaginary(), q.GetReal()], robot_scale)
        body_inverse = cache.GetLocalToWorldTransform(body).GetInverse()
        parts = []
        for child in ('MiniNeedle', 'MiniNeedleTip'):
            prim = runtime.GetPrimAtPath(path + '/' + child)
            if not prim.IsValid() or not prim.IsA(UsdGeom.Mesh):
                raise ValueError('Missing needle mesh: ' + str(prim.GetPath()))
            mesh = UsdGeom.Mesh(prim)
            transform = cache.GetLocalToWorldTransform(prim) * body_inverse
            vertices = np.array([transform.Transform(Gf.Vec3d(*map(float, v))) for v in mesh.GetPointsAttr().Get()]) * runtime_length
            triangles = triangulate_faces(mesh.GetFaceVertexIndicesAttr().Get(), mesh.GetFaceVertexCountsAttr().Get())
            part = mesh_mass_properties(vertices, triangles, steel_density_kg_m3)
            part.update(prim_path=str(prim.GetPath()), density_kg_m3=steel_density_kg_m3)
            parts.append(part)
        # The authored shaft and tip meet at one z plane; reject geometry
        # revisions that would invalidate direct additive volume integration.
        shaft_hi = parts[0]['audit']['bounds_m'][1][2]
        tip_lo = parts[1]['audit']['bounds_m'][0][2]
        if shaft_hi > tip_lo + 1e-12:
            raise ValueError('Needle parts overlap in z; union integration required')
        result = composite_mass_properties([base, *parts])
        result.update(body_name=name, base=base, needle_parts=parts,
                      shaft_tip_z_gap_m=float(tip_lo - shaft_hi))
        fingers[name] = result
    return dict(schema='native-finger-geometry-inertia-v1', fingers=fingers,
                provenance=dict(source_base_asset=str(source_path), runtime_mesh_asset=str(runtime_path),
                    source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    runtime_sha256=hashlib.sha256(runtime_path.read_bytes()).hexdigest(),
                    robot_scale=robot_scale, steel_density_kg_m3=steel_density_kg_m3,
                    source_length_unit_m=source_length, source_mass_unit_kg=source_mass,
                    runtime_length_unit_m=runtime_length, assets_modified=False,
                    scope='Declared source-base inertial model plus homogeneous steel authored needle meshes; not measured calibration',
                    assumptions=['Source-base constant-density geometric scaling',
                        'Shaft and tip have no positive-volume overlap',
                        'Original base and attached needle are separate material parts',
                        'Polygon faces use fan triangulation; mesh self-intersection is not generally certified']))
