"""Nominal-mount check; Isaac servo render is the independent acceptance run."""
from capture import commands,ptr,P64
from pathlib import Path
import numpy as np,ctypes,json
D=Path(__file__).resolve().parent
poses,meta=commands();a=np.array(meta['initial_center_um'])
lib=ctypes.CDLL(str(D/'backend.so'));lib.init.argtypes=[P64,P64];lib.init.restype=ctypes.c_void_p
lib.advance.argtypes=[ctypes.c_void_p,P64,P64];c=lib.init(ptr(a),ptr(poses[0]))
out=np.zeros(30);rows=[]
for pose in poses[9::10]:assert lib.advance(c,ptr(pose),ptr(out))==0;rows.append(out.copy())
y=np.array(rows);print(json.dumps(dict(final=y[-1].tolist(),error=float(np.linalg.norm(y[-1,:2])),max_lift=float(y[:,24].max()))))
