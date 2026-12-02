"""Check saved quantitative inputs without regenerating any episode copies."""
from pathlib import Path
import csv,json,math,statistics
P=Path(__file__).resolve().parents[1]
def rows(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
checks=[]
specs=[('data/two_task_comparison_design',['task','model'],'final_center_error_um','error_mean_um','successes'),
       ('reconstructed-ablation-design-20261107/single-column-128',['variant'],'error_um','mean_error_um','success_count'),
       ('reconstructed-budget-grid-20261107',['H','K','precision'],'final_planar_error_um','mean_final_error_um','success_count')]
for folder,keys,error_field,mean_field,count_field in specs:
    raw=rows(P/folder/'episodes.csv');summ=rows(P/folder/'summary.csv')
    for s in summ:
        rr=[r for r in raw if all(r[k]==s[k] for k in keys)]
        assert len(rr)==128
        good=sum(r['success']=='True' for r in rr);close(good,s[count_field]);close(100*good/128,s['success_percent'])
        errors=[float(r[error_field]) for r in rr];close(statistics.mean(errors),s[mean_field])
        if 'time_mean_s' in s:
            times=[float(r['elapsed_sim_s']) for r in rr]
            close(statistics.mean(times),s['time_mean_s']);close(statistics.stdev(times),s['time_sd_s']);close(statistics.stdev(errors),s['error_sd_um'])
            for prefix,category in [('not_reached','not_reached'),('release_failure','release_withdrawal'),('other_failure','other_post_arrival')]:
                n=sum(r['failure_category']==category for r in rr);close(n,s[prefix+'_count']);close(100*n/(128-good),s[prefix+'_percent'])
        if 'mean_decision_latency_s' in s:
            close(statistics.mean(float(r['episode_mean_decision_latency_s']) for r in rr),s['mean_decision_latency_s'])
    checks.append(dict(folder=folder,groups=len(summ),episodes=len(raw)))
data=json.loads((P/'data/RECONSTRUCTED_ONLY_release_pairs.json').read_text(encoding='utf-8'))
for r in rows(P/'data/RECONSTRUCTED_ONLY_release_pairs_lines.csv'):
    count=data['methods'][r['model']][data['splits'].index(r['condition'])][data['counts_order'].index(r['outcome'])]
    close(count,r['count']);close(count/64*100,r['percent'])
print(json.dumps(dict(status='PASS',checks=checks,paired_points=40,scope='Arithmetic consistency of verified summaries and reconstructed copies; original execution logs are held separately.')))
