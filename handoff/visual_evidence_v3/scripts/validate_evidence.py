"""Check all active figure/table registry coverage and numerical source records."""
from pathlib import Path
import json,re,hashlib,math,csv
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'paper'
def expand(rel):
    text=(P/rel).read_text(encoding='utf-8')
    return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(m[1]+('.tex' if not m[1].endswith('.tex') else '')),text)
def audit():
    checks=[]
    def ck(name,passed):checks.append(dict(check=name,passed=bool(passed)))
    registry=json.loads((R/'PAPER_ASSET_REGISTRY.json').read_text(encoding='utf-8'))
    entries=registry['entries'];found=[]
    for doc in ['main.tex','supplementary.tex']:
        for m in re.finditer(r'\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}',expand(doc),re.S):
            found+=re.findall(r'\\label\{([^}]+)\}',m[2])
    ck('all active figures and tables registered',set(found)=={e['id'] for e in entries} and len(found)==len(entries))
    for e in entries:
        ck(e['id']+' declared source',bool(e['source_files']))
        for rel in e['source_files']:ck(e['id']+' source '+rel,(R/rel).is_file())
        for a in e['assets']:
            p=R/a['path'];ck(e['id']+' hash '+a['path'],p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256'])
    for name in ['external_baselines.csv','fixed_configurations.csv','selectors.csv']:
        for row in csv.DictReader((P/'data'/name).open(encoding='utf-8')):
            if row.get('aggregation')!='reported run mean':
                ck('Task1 aggregate '+row['id'],abs(100*int(row['successes'])/int(row['episodes'])-float(row['success_percent']))<=.0051)
    V=R/'sources/v225';beliefs={round(r['t'],3):r for r in map(json.loads,(V/'belief.jsonl').read_text().splitlines())}
    probes={round(r['t'],3):r for r in json.loads((V/'probe.json').read_text())}
    traces=[json.loads(x) for x in (V/'native-r1/trace.jsonl').read_text().splitlines()]
    values=[]
    for time in [21,28,31.5,36.5]:
        b=beliefs[time];m=json.loads((V/f'm0-{round(time*10)}.json').read_text());pr=probes[time]
        flags=np.array(m['paths']['flags'],bool);ck(str(time)+' best feasible',flags[m['best']].all())
        ck(str(time)+' candidate dimensions',np.array(m['proposal']).shape==(m['K'],m['H'],5) and np.array(m['paths']['tool']).shape==(m['K'],m['H'],3))
        for profile in ['FP16','W8A8']:
            a=np.array(pr[profile]['map']);ck(str(time)+' '+profile+' MAE',a.shape==(16,16) and np.isclose(a.mean(),pr[profile]['h_mae'],rtol=1e-4))
        trace=traces[b['i']];ck(str(time)+' RGB/trace alignment',abs(trace['t']-time)<1/120+.00001)
        values.append(dict(time_s=time,contact_scores=b['contact'],feasible=int(flags.all(1).sum()),best=m['best'],
            support_nN=trace['y'][23],fp16_h_mae=pr['FP16']['h_mae'],w8a8_h_mae=pr['W8A8']['h_mae']))
    v=values[2];ck('paper shear support score 0.07',round(v['contact_scores'][2],2)==.07);ck('paper support 6.24 nN',round(v['support_nN'],2)==6.24)
    ck('paper feasible counts 6 then 16',values[2]['feasible']==6 and values[3]['feasible']==16)
    (R/'reports').mkdir(exist_ok=True)
    (R/'reports/diagnostic_values.json').write_text(json.dumps(values,indent=2))
    result=dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',n_checks=len(checks),figures=10,tables=11,
        scope='asset/source integrity and displayed numeric consistency; not a complete experimental trial audit',
        checks=checks,failures=[c for c in checks if not c['passed']])
    (R/'reports/validation.json').write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    r=audit();print(json.dumps({k:v for k,v in r.items() if k!='checks'}));raise SystemExit(0 if r['status']=='PASS' else 1)
