import json,os,sys,time,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
for _ in range(250):
    if (D/'native-r1/failure.txt').exists():raise RuntimeError((D/'native-r1/failure.txt').read_text())
    if (D/'native-r1/result.json').exists() and not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    time.sleep(5)
assert json.loads((D/'native-r1/result.json').read_text())['passed']
with (D/'observer.log').open('w') as f:
    subprocess.run([sys.executable,'-u',str(D/'belief.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
