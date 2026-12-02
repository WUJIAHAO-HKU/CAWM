import numpy as np

def validate_observation(obs):
    required=('rgb','camera_K','camera_world_from_camera')
    missing=[k for k in required if k not in obs]
    if missing: raise ValueError('missing public observation keys: '+','.join(missing))
    rgb=np.asarray(obs['rgb'])
    if rgb.ndim != 4 or rgb.shape[0] != 2 or rgb.shape[-1] != 3: raise ValueError('invalid dual RGB shape')
    if not np.isfinite(rgb.astype(np.float32)).all(): raise ValueError('nonfinite RGB')
    for k in ('camera_K','camera_world_from_camera'):
        if not np.isfinite(np.asarray(obs[k])).all(): raise ValueError('nonfinite '+k)
    return True
