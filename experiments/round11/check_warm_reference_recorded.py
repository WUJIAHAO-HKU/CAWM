"""Audit optimizer math on immutable recorded development candidates."""
from pathlib import Path
import json, math, numpy as np
from transfer_public_targets import connection
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    with s.open(D+'/jobs/M0-H1/seed2026112101/public-policy-calls.jsonl') as f:
        rows=[json.loads(v) for v in f.read().decode().splitlines()]
finally:s.close();c.close()

def white(a,sigma=.35,rho=.8):
    return np.concatenate((a[...,:1,:]/sigma,(a[...,1:,:]-rho*a[...,:-1,:])/(sigma*math.sqrt(1-rho*rho))),axis=-2)

results=[]
for row in rows:
    p=row.get('record',{}).get('planner',{})
    for it in p.get('iterations',[]):
        if 'weights' not in it:continue
        a=np.array(it['proposals']);mu=a[0];score=np.array(it['scores']);valid=np.array(it['feasible'],dtype=bool)
        scale=np.std(score[valid]);scale=scale if scale>1e-6 else 1.
        values=[]
        for alpha in [1.,.05]:
            log_ratio=-(white(alpha*mu)[None]*white(a-alpha*mu[None])).sum((1,2))
            logits=(score-score[valid].max())/scale+log_ratio;logits[~valid]=-np.inf
            w=np.exp(logits-np.max(logits));w/=w.sum()
            # Direct Gaussian log densities independently verify the ratio.
            density=-.5*np.square(white(a-(1-alpha)*mu)).sum((1,2))+.5*np.square(white(a-mu)).sum((1,2))
            centered_ratio=log_ratio-log_ratio[0];centered_density=density-density[0]
            assert np.max(np.abs(centered_ratio-centered_density))<1e-10
            values.append(dict(alpha=alpha,ESS=float(1/(w*w).sum()),max_weight=float(w.max()),
                               expected_predicted_score=float(w[valid]@score[valid]),
                               original_weight_max_error=float(np.max(np.abs(w-np.array(it['weights'])))) if alpha==1 else None))
        assert values[0]['original_weight_max_error']<3e-5,values[0]
        results.append(dict(index=row['index'],cases=values))
report=dict(scope='Same recorded public development proposals/scores, no new actions or truth inputs',
            Gaussian_reference_ratio_matches_density_formula=True,alpha1_reproduces_recorded_weights=True,
            same_fixed10_data_and_all_neural_and_physical_modules_retained=True,
            rows=results,task_success_established=False)
(H/'WARM_REFERENCE_RECORDED_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(calls=len(results),median_old_ESS=float(np.median([r['cases'][0]['ESS'] for r in results])),
                     median_new_ESS=float(np.median([r['cases'][1]['ESS'] for r in results])),
                     max_original_weight_error=max(r['cases'][0]['original_weight_max_error'] for r in results))))
