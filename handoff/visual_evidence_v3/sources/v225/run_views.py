from pathlib import Path
import subprocess,sys,json,time,concurrent.futures
D=Path(__file__).resolve().parent
def execute(script,args=(),log=None):
    with (D/(log or (script+'.log'))).open('w') as f:
        subprocess.run([sys.executable,'-u',str(D/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
def neural_view():
    execute('design.py',['1'],'design1.log')
def candidates():
    for _ in range(1200):
        if len(list(D.glob('m0-[0-9]*.json')))==6 and len((D/'search.jsonl').read_text().splitlines())==sum(x['anchor'] for x in json.loads((D/'schedule.json').read_text())):break
        time.sleep(3)
    execute('design.py',['2'],'design2.log')
def precision_view():
    for _ in range(200):
        if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
        time.sleep(3)
    execute('qat_belief.py',['--snapshots'],'qat-observe.log')
    execute('qat_probe.py')
    execute('film.py')
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    jobs=[pool.submit(f) for f in (neural_view,candidates,precision_view)]
    for j in jobs:j.result()
