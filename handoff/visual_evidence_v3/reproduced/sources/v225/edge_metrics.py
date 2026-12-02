import numpy as np
def assess(A,t,center,half):
    clearance=half-np.abs(A[:,:2]-center).max(axis=1)
    # First actual return of substrate load after full lift.
    lift=np.flatnonzero(A[:,24]>10)[0]
    touch=lift+np.flatnonzero(A[lift:,23]>.01)[0]
    release=A[-1,28]
    rr=int(np.searchsorted(t,release))
    def event(i):
        return dict(t=float(t[i]),xy_um=A[i,:2].tolist(),inset_um=float(clearance[i]))
    drift=float(np.linalg.norm(A[rr:,:2]-A[rr,:2],axis=1).max())
    return dict(first_placement=event(touch),separation=event(rr),end=event(-1),
                min_inset_after_touch_um=float(clearance[touch:].min()),max_xy_motion_after_separation_um=drift,
                passed=bool(0<clearance[touch]<=12 and 0<clearance[-1]<=12 and clearance[touch:].min()>0 and drift<2 and release>28))
