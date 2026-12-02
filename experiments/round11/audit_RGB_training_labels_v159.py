"""Read-only training-label audit against an independent RGB-outline fit; no simulator truth."""
from pathlib import Path
import hashlib
import itertools
import json
import math
import os
import time
import traceback
import numpy as np
import torch

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
B = Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
from public_completion_silhouette_geometry_v151 import fit
from public_rgb_pose_fit_v126 import PoseFitConfig, quotient_rotation_distance, CORNERS


def triangulate(pixels, K, T):
    rays = np.einsum('vij,vkj->vki', np.linalg.inv(K),
                     np.concatenate((pixels, np.ones(pixels.shape[:-1] + (1,))), -1))
    rays = np.einsum('vij,vkj->vki', T[:, :3, :3], rays)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    points = []
    for i in range(pixels.shape[1]):
        projectors = np.eye(3)[None] - rays[:, i, :, None] * rays[:, i, None, :]
        point = np.linalg.solve(projectors.sum(0),
                                np.einsum('vij,vj->i', projectors, T[:, :3, 3]))
        points.append(point)
    return np.asarray(points)


def save(output):
    output['epoch'] = time.time()
    temporary = F / 'TRAINING_LABEL_AUDIT_V159.pending'
    temporary.write_text(json.dumps(output, indent=2))
    temporary.replace(F / 'TRAINING_LABEL_AUDIT_V159.json')


def main():
    manifest = json.loads((B / 'labels/manifest.json').read_text())
    public_manifest = json.loads((B / 'dataset/manifest.json').read_text())
    rows = {r['episode_id']: r for r in public_manifest['episodes']}
    output = dict(pid=os.getpid(), phase='running', training_files_modified=False,
                  private_simulator_states_read=False, model_weights_loaded=False,
                  actual_training_updates=0, rows=[],
                  interpretation='Disagreement between two RGB label estimators, not independently measured training pose error')
    cfg = PoseFitConfig(starts=4, max_nfev=50, minimum_convexity=.65,
                        minimum_pixels=48, maximum_aspect=3.5, minimum_visible_corners=3)
    for index in [0, 2, 5, 9]:
        label_entry = manifest['episodes'][index]
        assert label_entry['split'] == 'train'
        name = label_entry['episode_id']
        label_path = B / 'labels' / label_entry['shard']
        assert hashlib.sha256(label_path.read_bytes()).hexdigest() == label_entry['sha256']
        labels = torch.load(label_path, map_location='cpu', weights_only=True)
        public = torch.load(B / 'dataset' / rows[name]['shard'], map_location='cpu', weights_only=True)
        observation = public['observations']
        for frame in [20, 30, 40, 50]:
            images = observation['rgb'][frame].numpy().transpose(0, 2, 3, 1)
            K = observation['intrinsic'][frame].numpy().astype(float)
            T = observation['camera_to_world'][frame].numpy().astype(float)
            fitted = fit(dict(zip(('fixed_detail', 'wrist'), images)), K, T, 50e-6, config=cfg)
            row = dict(episode_id=name, frame=frame, original_fit_valid=bool(labels['fit_valid'][frame]),
                       outline_accepted=fitted['accepted'], outline_reason=fitted['reason'],
                       outline_metrics=fitted['metrics'])
            if fitted['accepted'] and row['original_fit_valid']:
                center = triangulate(labels['com_projection_px'][frame].numpy()[:, None].astype(float), K, T)[0]
                points = triangulate(labels['object_corners_px'][frame].numpy().astype(float), K, T)
                source = CORNERS * 25e-6
                U, _, Vt = np.linalg.svd(source.T @ (points - points.mean(0)))
                rot = Vt.T @ U.T
                if np.linalg.det(rot) < 0:
                    Vt[-1] *= -1
                    rot = Vt.T @ U.T
                row.update(center_label_disagreement_um=float(np.linalg.norm(center - fitted['position_m']) * 1e6),
                           center_label_minus_outline_um=((center - fitted['position_m']) * 1e6).tolist(),
                           orientation_label_disagreement_deg=math.degrees(quotient_rotation_distance(rot, fitted['rotation_matrix'])))
            output['rows'].append(row)
            save(output)
    accepted = [r for r in output['rows'] if 'center_label_disagreement_um' in r]
    a = np.array([r['center_label_disagreement_um'] for r in accepted])
    q = np.array([r['orientation_label_disagreement_deg'] for r in accepted])
    output.update(phase='complete', CUDA_started=torch.cuda.is_initialized(),
                  accepted_comparisons=len(accepted),
                  center_label_disagreement_um=dict(median=float(np.median(a)), maximum=float(a.max())) if len(a) else None,
                  orientation_label_disagreement_deg=dict(median=float(np.median(q)), maximum=float(q.max())) if len(q) else None)
    assert not output['CUDA_started']
    save(output)
    print(json.dumps({k:v for k,v in output.items() if k != 'rows'}))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        (F / 'TRAINING_LABEL_AUDIT_ERROR_V159.json').write_text(json.dumps(
            dict(error=repr(error), traceback=traceback.format_exc(), epoch=time.time()), indent=2))
        raise
