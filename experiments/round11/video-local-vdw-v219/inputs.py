"""Extract gripper boundary motion only. The cube is initialized once."""
from pathlib import Path
import gzip, json, hashlib
import numpy as np

here = Path(__file__).resolve().parent
source = here.parent / 'video-flat-release-v218/flat-symmetric-full-r8-videos'
origin = np.array(json.loads((source/'SCENE.json').read_text())['goal_center_m'])
origin[2] -= 25.1e-6
with gzip.open(source/'physics_ticks.jsonl.gz', 'rt') as stream, (here/'jaw_motion.dat').open('w') as out:
    first = True
    for line in stream:
        row = json.loads(line)
        if first:
            initial = (np.array(row['position_m'])-origin)*1e6
            first = False
        tips = (np.array(row['tips'])-origin)*1e6
        print(row['time_s'], *tips.ravel(), file=out)
params = dict(initial_center_um=initial.tolist(), goal_in_plane_um=[0,0],
              source_origin_m=origin.tolist(), input_sha256=hashlib.sha256((here/'jaw_motion.dat').read_bytes()).hexdigest(),
              native_source_run='flat-symmetric-full-r8', cube_side_um=50, density_kg_m3=7870,
              nominal_tip_radius_um=3.9, effective_vdw_radius_um=2.5, A_J=6e-20, cutoff_offset_nm=1.0,
              note='Prescribed jaw poses from the scripted native run. Local sphere proxy and surface parameters are assumed. Native cube poses are excluded after initialization.')
(here/'inputs.json').write_text(json.dumps(params,indent=2))
print(initial)
