from pathlib import Path
import json,time,subprocess,sys,os
D=Path(__file__).resolve().parent;C=D/'native-r1'
def run(file,args=()):
    with (D/(file+'.log')).open('w') as f:
        subprocess.run([sys.executable,'-u',str(D/file),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
for _ in range(500):
    if (C/'failure.txt').exists():raise RuntimeError((C/'failure.txt').read_text())
    if (C/'result.json').exists() and not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    time.sleep(3)
assert json.loads((C/'result.json').read_text())['passed']
enc=subprocess.Popen([sys.executable,str(D/'encode.py'),str(C)],stdout=(D/'encode.log').open('w'),stderr=subprocess.STDOUT)
run('belief.py',['--snapshots'])
run('qat_probe.py')
assert enc.wait()==0
run('film.py')
