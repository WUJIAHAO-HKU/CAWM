"""Resume matched native trials, fit learned utility, then execute the closed loop.

This pipeline never fills a missing trial or changes an endpoint into a pass.
"""
from pathlib import Path
import hashlib,json,subprocess,sys,time,traceback
from runtime import D,LD,sha

def write(name,value):
    p=D/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)

def main():
    manifest=json.loads((D/'UTILITY_MANIFEST.json').read_text())
    # Minimal integration catalogue exercises all three allocation dimensions.
    ids=['FP16-H1-K8','W8A8-H1-K8','FP16-H1-K16','W8A8-H3-K8']
    pilot=dict(manifest,catalogue=[c for c in manifest['catalogue'] if c['id'] in ids],
      scope='four-configuration learned allocation integration pilot; not paper performance evidence')
    write('PILOT_MANIFEST.json',pilot)
    rows=[];sources=[]
    status=dict(state='collecting',completed_trials=0,total_trials=12,all_passed=False)
    for seed,prefix in [(2026112101,0),(2026112101,1),(2026112102,0)]:
        for cfg in ids:
            name=f'utility-{seed}-p{prefix}-{cfg}'
            known={(2026112101,0,'FP16-H1-K8'):'utility-first-r1',
                   (2026112101,0,'W8A8-H1-K8'):'utility-int8-r2'}
            out=D/known.get((seed,prefix,cfg),name)
            status.update(current=dict(seed=seed,prefix=prefix,config=cfg,output=str(out)))
            write('PIPELINE_STATUS.json',status)
            if not (out/'result.json').exists():
                if out.exists():raise RuntimeError('Incomplete run retained; inspect before retry: '+str(out))
                with (D/(name+'.log')).open('w') as log:
                    code=subprocess.run([sys.executable,'-u',str(D/'collect_utility.py'),'--seed',str(seed),
                      '--prefix',str(prefix),'--config',cfg,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
                if not (out/'result.json').exists():raise RuntimeError(f'Trial terminated without result: {out}; exit={code}')
            row=json.loads((out/'result.json').read_text())
            if not row.get('completed'):raise RuntimeError('Native trial failed: '+str(out)+' '+str(row.get('error')))
            if row['configuration']['id']!=cfg or row['seed']!=seed or row['prefix']!=prefix:raise RuntimeError('Trial identity mismatch')
            rows.append(row);sources.append(dict(path=str(out/'result.json'),sha256=sha(out/'result.json')))
            status['completed_trials']=len(rows);write('PIPELINE_STATUS.json',status)
            print('COMPLETE',len(rows),'/12',cfg,seed,prefix,flush=True)
    (D/'utility_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write('UTILITY_SOURCES.json',sources)
    sys.path.insert(0,str(LD));from fit_utility_recorded import train
    report=train(rows,pilot,D/'utility.pt')
    status.update(state='allocator_trained',allocator=report);write('PIPELINE_STATUS.json',status)
    print('ALLOCATOR_TRAINED',report,flush=True)
    out=D/'task2-learned-r1'
    with (D/'task2-learned-r1.log').open('w') as log:
        code=subprocess.run([sys.executable,'-u',str(D/'native_chain.py'),'--output',str(out),
          '--seed','2026112102','--controls','300'],stdout=log,stderr=subprocess.STDOUT,timeout=86400).returncode
    result=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else dict(outcome='no_result',exit_code=code)
    status.update(state='closed_loop_finished',task2=result,all_passed=False)
    write('PIPELINE_STATUS.json',status)
    # Only the independent comprehensive verifier may grant all_passed.
    print('CLOSED_LOOP_FINISHED',result,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        previous=json.loads((D/'PIPELINE_STATUS.json').read_text()) if (D/'PIPELINE_STATUS.json').exists() else {}
        previous.update(state='failed',all_passed=False,error=repr(e),traceback=traceback.format_exc())
        write('PIPELINE_STATUS.json',previous);raise
