"""Exercise the deployed C ABI. Mount and particle coordinates are in micrometres."""
from pathlib import Path
import numpy as np, ctypes,json
from capture import ptr,P64
D=Path(__file__).resolve().parent
so=ctypes.CDLL(str(D/'backend.so'))
so.init.argtypes=[P64,P64];so.init.restype=ctypes.c_void_p
so.advance.argtypes=[ctypes.c_void_p,P64,P64];so.finish.argtypes=[ctypes.c_void_p]
def mounts(a): return np.array([[0.,-a,25.],[0.,a,25.]])
c=so.init(ptr(np.array([0.,0.,25.00005])),ptr(mounts(30.))); y=np.zeros(30);rows=[]
try:
    for i in range(240):
        t=(i+1)/120
        a=30-2*min(1.,t/.4)+8*min(1.,max(0.,(t-.6)))
        assert so.advance(c,ptr(mounts(a)),ptr(y))==0
        rows.append(y.copy())
finally:so.finish(c)
p,q=rows[71],rows[191]
out=dict(right_pad_travel_um=float(q[17]-p[17]),cube_center_follow_um=float(q[1]-p[1]),original_patch_follow_um=float(q[26]-p[26]),right_vdw_nN=float(q[20]), initial_noncontact_nN=float(rows[0][20]))
out['passed']=bool(out['cube_center_follow_um']>1 and out['original_patch_follow_um']>1 and out['right_vdw_nN']>.001 and out['initial_noncontact_nN']==0)
(D/'mechanics-check.json').write_text(json.dumps(out,indent=2));print(out);assert out['passed']
