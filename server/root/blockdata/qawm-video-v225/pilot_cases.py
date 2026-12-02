from pathlib import Path
import json,ctypes,sys,numpy as np
from capture import commands,ptr,P64
from edge_metrics import assess
D=Path(__file__).resolve().parent
p=json.loads((D/'placement.json').read_text());p.update(cut_x_um=float(sys.argv[1]),cut_z_um=float(sys.argv[2]))
poses,_=commands(p); a=np.array([-149.956404684,-1.716095085,25.099974435])
lib=ctypes.CDLL(str(D/'backend.so'));lib.init.argtypes=[P64,P64];lib.init.restype=ctypes.c_void_p
lib.advance.argtypes=[ctypes.c_void_p,P64,P64];c=lib.init(ptr(a),ptr(poses[0]))
out=np.zeros(30);rows=[]
for pose in poses[9::10]:
    assert lib.advance(c,ptr(pose),ptr(out))==0
    rows.append(out.copy())
A=np.array(rows);t=(np.arange(len(A))+1)/120
print(p,assess(A,t,np.zeros(2),32), 'right-force-after=',A[-120:,20].max(),flush=True)
