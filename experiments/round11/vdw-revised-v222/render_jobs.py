from pathlib import Path
import concurrent.futures,json,time,subprocess,sys
D=Path(__file__).resolve().parent
def worker(mode):
    for _ in range(1800):
        if mode==1:
            ready=(D/'belief.jsonl').exists() and len((D/'belief.jsonl').read_text().splitlines())==259
        else:ready=len(list(D.glob('m0-[0-9]*.json')))==6
        if ready:break
        time.sleep(3)
    else:raise TimeoutError(mode)
    with (D/f'design{mode}.log').open('w') as f:
        subprocess.run([sys.executable,str(D/'design.py'),str(mode)],stdout=f,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(worker,[1,2]))
