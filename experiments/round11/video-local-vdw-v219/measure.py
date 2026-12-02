import json,sys
from pathlib import Path
import numpy as np

def summarize(path):
    df=np.genfromtxt(path,delimiter=',',names=True)
    if len(df)!=31080 or not np.all(np.isfinite(df.view(float))):
        raise ValueError(str(path))
    t=df['t']
    def at(time):return df[np.abs(t-time).argmin()]
    start,end=at(16.7),at(18.7)
    supported=(df['support_nN']>0.01)
    open_rows=(t>=16.7)&(t<=18.7)
    tip_delta=end['tip_y']-start['tip_y']
    window=t>=24.90
    position=np.column_stack([df[key] for key in ['x','y','z']])
    final=position[-1]
    after=t>=18.7
    detached=np.flatnonzero(after & (df['force_nN']<1e-3))
    permanent_candidates=np.flatnonzero(after & (np.maximum.accumulate(df['force_nN'][::-1])[::-1]<1e-3))
    return dict(trial=path.stem, lifted_during_transport=bool(df['min_z_um'][(t>12)&(t<14)].min()>10),
        jaw_open_um=float(tip_delta),original_patch_follow_um=float(end['patch_y']-start['patch_y']),
        original_patch_open_gap_max_nm=float(np.maximum(0,df['original_gap_um'][open_rows]).max()*1000),
        cube_open_um=float(end['y']-start['y']),post_open_peak_force_nN=float(df['force_nN'][after].max()),
        first_weak_force_s=float(t[detached[0]]) if len(detached) else None,
        sustained_weak_force_s=float(t[permanent_candidates[0]]) if len(permanent_candidates) else None,
        final_right_force_nN=float(df['force_nN'][-1]),final_right_gap_um=float(df['gap_um'][-1]),
        final_supported=bool(np.all(supported[window])),stable_drift_um=float(np.linalg.norm(position[window]-position[window][0],axis=1).max()),
        final_xy_error_um=float(np.linalg.norm(final[:2])),final_center_um=final.tolist(),
        final_success=bool(np.all(supported[window]) and np.all(df['force_nN'][window]<1e-3) and
          np.linalg.norm(position[window]-position[window][0],axis=1).max()<2 and np.linalg.norm(final[:2])<10 and
          df['min_z_um'][(t>12)&(t<14)].min()>10),
        minimum_separation_proxy_nm=float(df['gap_um'].min()*1000),minimum_support_gap_nm=float(df['min_z_um'].min()*1000))
if __name__=='__main__':
    root=Path(sys.argv[1]);summary=[summarize(p) for p in sorted(root.glob('*.csv'))]
    (root/'summary.json').write_text(json.dumps(summary,indent=2));print(len(summary))
