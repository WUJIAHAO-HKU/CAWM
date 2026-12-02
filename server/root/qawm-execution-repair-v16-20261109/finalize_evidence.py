"""Seal evidence after independent execution checks finish, including failures."""
from pathlib import Path
import subprocess,sys,time
D=Path(__file__).resolve().parent
end=time.monotonic()+36*3600
while not (D/'WATCH_RESULT.json').exists():
    if time.monotonic()>end:raise TimeoutError('Independent checks did not finish')
    time.sleep(15)
subprocess.run([sys.executable,str(D/'audit_actions.py')],check=False)
subprocess.run([sys.executable,str(D/'seal_evidence.py')],check=True)
