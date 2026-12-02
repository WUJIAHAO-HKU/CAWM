"""Recompute authored summaries. No episode-level measurements are generated."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
def read(root=ROOT):
    rows=[json.loads(x) for x in (root/'synthetic/aggregates/metrics.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    counts=json.loads((root/'synthetic/pairs/counts.json').read_text(encoding='utf-8'))
    return rows,counts

def compute(root=ROOT):
    rows,counts=read(root)
    out=dict(data_origin='synthetic',status='NOT_MEASURED',policy_comparison=[],ablation=[],qat=[],allocation=[],paired_release=[],latency_breakdown={})
    for study in ['policy_comparison','ablation','qat','allocation']:
        methods=list(dict.fromkeys(r['method'] for r in rows if r['study']==study))
        for method in methods:
            data=[r for r in rows if r['study']==study and r['method']==method]
            item=dict(method=method,values=[dict(condition=r['condition'],metric=r['metric'],value=r['value'],unit=r['unit']) for r in data])
            sr={r['condition']:r['value'] for r in data if r['metric']=='episode_success_percent'}
            if 'task2_nominal' in sr and 'task2_persistent' in sr:item['persistent_minus_nominal_pp']=sr['task2_persistent']-sr['task2_nominal']
            out[study].append(item)
    for method in dict.fromkeys(r['method'] for r in counts):
        rr=[r for r in counts if r['method']==method]
        total=sum(r['n_pairs'] for r in rr)
        both=sum(r['counts']['both correct'] for r in rr)
        individual=sum(2*r['counts']['both correct']+r['counts']['withdrawal member only']+r['counts']['shear member only'] for r in rr)
        out['paired_release'].append(dict(method=method,splits=rr,pairs_correct=both,n_pairs=total,
            states_correct=individual,n_states=2*total,pair_percent=100*both/total,state_percent=100*individual/(2*total)))
    for method in ['Fixed high','Learned allocator']:
        rr=[r for r in rows if r['study']=='allocation_breakdown' and r['method']==method]
        out['latency_breakdown'][method]=dict(components={r['metric']:r['value'] for r in rr},total=sum(r['value'] for r in rr))
    return out

if __name__=='__main__':
    out=ROOT/'reproduced';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(compute(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Wrote reproduced/summary.json — synthetic aggregate reproduction only')
