from pathlib import Path
import subprocess,sys,time,os
D=Path(__file__).resolve().parent
while True:
 pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 if not pids.strip() and len((D/'belief.jsonl').read_text().splitlines())==259:break
 time.sleep(3)
subprocess.run([sys.executable,'-u',str(D/'belief.py'),'--snapshots'],check=True)
