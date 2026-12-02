"""Compare the Task1 Python law with the actual Task2 C++ law in SI units."""
from pathlib import Path
import ctypes,hashlib,json,subprocess
import numpy as np
from task1_native_replay import law
D=Path(__file__).resolve().parent;SRC=Path('/root/blockdata/qawm-task2-vdw-eval-v226/contact.cpp')
wrapper=D/'force_probe.cpp';binary=D/'force_probe.so'
wrapper.write_text('#define main unused_contact_main\n#include "'+str(SRC)+'"\n#undef main\nextern "C" double probe(double g,double p,double d){return attraction(g,p,d);}\n')
subprocess.run(['g++','-O2','-shared','-fPIC',str(wrapper),'-o',str(binary)],check=True)
lib=ctypes.CDLL(str(binary));lib.probe.argtypes=[ctypes.c_double]*3;lib.probe.restype=ctypes.c_double
gap=np.linspace(0,40e-9,1601);rows=[]
for peak in (1e-9,25e-9):
    for g in gap:rows.append([g,peak,law(g,peak),lib.probe(g*1e6,peak*1e9,.001)*1e-9])
rows=np.array(rows);np.savetxt(D/'vdw_force_samples.csv',rows,delimiter=',',header='gap_m,peak_n,task1_force_n,task2_native_force_n',comments='')
error=float(np.max(np.abs(rows[:,2]-rows[:,3])))
report=dict(data_origin='executed_analytical_law_probe',samples=len(rows),max_abs_error_n=error,
     equal=bool(error<1e-22),task1_monotone=bool(all(np.all(np.diff(rows[i:i+len(gap),2])<=1e-24) for i in (0,len(gap)))),
     cutoff_zero=bool(np.all(rows[rows[:,0]>=20e-9,3]==0)),material_calibrated=False,
     source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),probe_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
     scope='force-law equality only; does not establish old episodes used this law or validate release dynamics')
(D/'FORCE_LAW_VALIDATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
assert report['equal'] and report['task1_monotone'] and report['cutoff_zero']
