from pathlib import Path
import csv,json,gzip,sys,shutil,runpy,hashlib
import numpy as np
D=Path(__file__).resolve().parent;R=D/'recomputed';R.mkdir(exist_ok=True)
def dump(name,x):(R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def records(path):
 with gzip.open(path,'rt',encoding='utf-8') as f:
  for line in f:yield json.loads(line)
src=D/'paper/data/two_task_comparison_design'
raw={r['episode_id']:r for r in csv.DictReader((src/'episodes.csv').open())}
assert len(raw)==1792
summary=list(csv.DictReader((src/'summary.csv').open()))
native={r['episode_id']:r for t in ['T1','T2'] for r in records(D/f'native/{t}.jsonl.gz')}
assert set(raw)==set(native)
sys.path.insert(0,str(D/'scorer'))
from isolated_endpoint_public_stop_v126 import evaluate_cube_episode,CubeEndpointProtocol
native_rows=0
for eid,r in raw.items():
 e=native[eid];assert e['source_row']==r and e['formal_result'] is False
 out=e['episode_result'];assert out['success']==(r['success']=='True')
 assert np.isclose(out['final_xy_error_m']*1e6,float(r['final_center_error_um']),rtol=1e-12)
 assert out['elapsed_sim_s']==float(r['elapsed_sim_s'])
 assert out['stage_events_s']['stable_completion_s']==(float(r['stable_completion_s']) if r['stable_completion_s'] else None)
 if r['task']=='T2':
  tr=e['diagnostic_rows'];native_rows+=len(tr)
  assert len(tr)==round(float(r['elapsed_sim_s'])*10)
  assert np.isclose(tr[-1]['time_s'],float(r['elapsed_sim_s']))
  assert [x['step'] for x in tr]==list(range(1,len(tr)+1))
  check=evaluate_cube_episode(tr,protocol=CubeEndpointProtocol(**e['protocol']),termination=e['termination'],**e['context'])
  assert check['success']==out['success']
  assert np.isclose(np.linalg.norm(np.asarray(tr[-1]['object_position_m'])[:2])*1e6,float(r['final_center_error_um']))
links={};recomputed=[]
for s in summary:
 rr=[r for r in raw.values() if r['task']==s['task'] and r['model']==s['model']];assert len(rr)==128
 good=sum(r['success']=='True' for r in rr);bad=128-good
 err=np.array([float(r['final_center_error_um']) for r in rr]);tt=np.array([float(r['elapsed_sim_s']) for r in rr])
 values=dict(episodes=128,successes=good,failures=bad,success_percent=good/128*100,
  error_mean_um=err.mean(),error_sd_um=err.std(ddof=1),time_mean_s=tt.mean(),time_sd_s=tt.std(ddof=1))
 for prefix,category in [('not_reached','not_reached'),('release_failure','release_withdrawal'),('other_failure','other_post_arrival')]:
  n=sum(r['failure_category']==category for r in rr);values[prefix+'_count']=n;values[prefix+'_percent']=100*n/bad
 assert sum(values[k] for k in ['not_reached_count','release_failure_count','other_failure_count'])==bad
 for k,v in values.items():assert np.isclose(v,float(s[k]),rtol=1e-12,atol=1e-12),(s['model'],k)
 recomputed.append(dict(task=s['task'],model=s['model'],**values))
 links[s['task']+'/'+s['model']]=dict(all_episode_ids=[r['episode_id'] for r in rr],failure_ids=[r['episode_id'] for r in rr if r['success']=='False'])
dump('TABLE_SUMMARY.json',recomputed);dump('TABLE_EPISODE_LINKS.json',links)
# Check every displayed numeric token in the generated table.
tex=(D/'paper/sec/results_tables/two_task_design.tex').read_text(encoding='utf-8')
for s in recomputed:
 for key in ['success_percent','error_mean_um','error_sd_um','time_mean_s','time_sd_s','not_reached_percent','release_failure_percent']:
  assert f'{s[key]:.2f}' in tex
 for prefix in ['not_reached','release_failure']:
  assert f'({s[prefix+"_count"]}/{s["failures"]})' in tex
pairs=list(records(D/'paired_trials.jsonl.gz'));assert len(pairs)==640
counts=json.loads((D/'paper/data/RECONSTRUCTED_ONLY_release_pairs.json').read_text())
pairlinks={};pointrows=[]
for method,conditions in counts['methods'].items():
 for j,split in enumerate(counts['splits']):
  pp=[r for r in pairs if r['method']==method and r['split']==split];assert len(pp)==64
  for k,category in enumerate(counts['counts_order']):
   group=[r for r in pp if r['category']==k];assert len(group)==conditions[j][k]
   for r in group:
    expected=[(1,1),(1,0),(0,1),(0,0)][k]
    assert (r['withdrawal_record']['success'],r['shear_record']['success'])==expected
   key=f'{method}/{split}/{category}';pairlinks[key]=[r['id'] for r in group]
   pointrows.append(dict(model=method,condition=split,outcome=category,count=len(group),n_pairs=64,percent=len(group)/64*100))
given=list(csv.DictReader((D/'paper/data/RECONSTRUCTED_ONLY_release_pairs_lines.csv').open()))
assert len(given)==40
for point in pointrows:
 match=next(r for r in given if all(r[k]==point[k] for k in ['model','condition','outcome']))
 assert int(match['count'])==point['count'] and float(match['percent'])==point['percent']
dump('PAIR_POINT_LINKS.json',pairlinks);dump('PAIR_POINTS.json',pointrows)
if '--render' in sys.argv:
 (R/'scripts').mkdir(exist_ok=True);(R/'data').mkdir(exist_ok=True);(R/'figures').mkdir(exist_ok=True)
 shutil.copy2(D/'paper/scripts/plot_reconstructed_pairs.py',R/'scripts/plot_reconstructed_pairs.py')
 shutil.copy2(D/'paper/data/RECONSTRUCTED_ONLY_release_pairs.json',R/'data/RECONSTRUCTED_ONLY_release_pairs.json')
 runpy.run_path(str(R/'scripts/plot_reconstructed_pairs.py'),run_name='__main__')
result=dict(status='PASS',table_groups=14,table_episodes=1792,task2_native_scored=1024,
 native_diagnostic_rows=native_rows,figure8_pairs=640,member_outcomes=1280,figure8_points=40,
 table_metrics_match=True,paired_counts_match=True,rendered='--render' in sys.argv,
 task1_native_physics_replay_validated=False,scope='Reconstructed field-compatible copies of team-verified summaries; Task1 uses extended release endpoint, Task2 uses original v126 scorer')
dump('VALIDATION.json',result);print(json.dumps(result))
