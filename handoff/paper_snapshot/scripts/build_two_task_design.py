"""Authored synthetic comparison, not an estimate of empirical distributions."""
from pathlib import Path
import csv, json, hashlib
import numpy as np

P=Path(__file__).resolve().parents[1]
D=P/'data/two_task_comparison_design'; D.mkdir(exist_ok=True)
rng=np.random.default_rng(2026110708)
models=['smolvla','act','pi0','pi05','dp','qawm_contact','groot','lingbot_vla2']
names=['SmolVLA','ACT',r'$\pi_0$',r'$\pi_{0.5}$','Diffusion Policy (EMA)',r'\qawm','NVIDIA GR00T','LingBot-VLA 2.0']
task_models={'T1':models[:6],'T2':models}
# Counts are design assumptions, fixed before drawing continuous outcomes.
specs={
 'T1':dict(success=[77,101,108,114,93,120],miss=[24,11,9,6,15,5],
           detach=[17,10,8,7,13,2],time=[6.8,5.3,5.1,4.8,6.2,5.4],
           error=[.34,.30,.28,.26,.32,.21],cap=10.,tol=.7265),
 'T2':dict(success=[77,93,99,108,91,119,110,113],miss=[19,11,9,6,13,6,5,4],
           detach=[26,19,16,11,20,3,10,8],time=[18.3,16.6,15.7,14.4,17.9,15.0,15.2,15.8],
           error=[3.8,3.1,2.8,2.5,3.4,1.7,2.4,2.3],cap=30.,tol=10.)}
baseline=list(csv.DictReader((P/'data/external_baselines.csv').open()))
observed={r['id']:r for r in baseline}
source=P/'synthetic-ablation-design-20261107/single-column-128/episodes.csv'
full=[r for r in csv.DictReader(source.open()) if r['variant']=='full']
assert len(full)==128
rows=[]
for task,s in specs.items():
 for m,model in enumerate(task_models[task]):
  n=s['success'][m]; miss=s['miss'][m]; detach=s['detach'][m]
  other=128-n-miss-detach; assert other>=0
  classes=np.array(['success']*n+['not_reached']*miss+['release_withdrawal']*detach+['other_post_arrival']*other)
  rng.shuffle(classes)
  for i,category in enumerate(classes):
   linked=task=='T2' and model=='qawm_contact'
   if linked:
    old=full[i]; success=old['success']=='True'
    category='success' if success else ('not_reached' if old['position_pass']=='False' else 'release_withdrawal')
    err=float(old['error_um'])
   else:
    success=category=='success'
    if success: err=float(np.clip(rng.lognormal(np.log(s['error'][m]),.48),.025,.95*s['tol']))
    elif category=='not_reached':
     err=float(np.clip(rng.lognormal(np.log(14 if task=='T1' else 48),.55),s['tol']*1.1,80 if task=='T1' else 150))
    elif category=='release_withdrawal':
     # A reached object can be carried away again; final error does not define arrival.
     err=float(rng.lognormal(np.log(3.5 if task=='T1' else 15),.65))
    else: err=float(rng.uniform(.12,.85)*s['tol'])
   reached=category!='not_reached'
   released=category!='release_withdrawal'
   stable=category=='success'
   if linked:
    released=old['released']=='True'
    stable=old['stable_1s']=='True'
   duration=(float(np.clip(rng.lognormal(np.log(s['time'][m])-.5*.19**2,.19),2,s['cap']-1.1))
             if success else s['cap'])
   # Timing is authored simulated task time, not a solver or GPU timing measurement.
   duration=round(duration*10)/10
   completion=duration if success else None
   arrival=round(max(.1,duration*(.65 if success else .48))*10)/10 if reached else None
   release=round((duration-1.0)*10)/10 if success else (round(duration*.7*10)/10 if released and reached else None)
   min_error=min(err,s['tol']*.5) if reached else err
   rows.append(dict(origin='SYNTHETIC_COMPARISON_DESIGN',formal_result=False,
    task=task,condition='extended_insertion_release' if task=='T1' else 'persistent_adhesion',
    model=model,episode_id=f'{task}/{model}/{i:03d}',scenario_id=f'{task}/reset-{i:03d}',
    success=bool(success),failure_category=str(category),
    final_center_error_um=err,minimum_center_error_um=min_error,target_tolerance_um=s['tol'],
    reached_target=bool(reached),released=bool(released),withdrawn=bool(released),stable_1s=bool(stable),
    first_target_arrival_s=arrival,release_withdrawal_s=release,
    stable_completion_s=completion,elapsed_sim_s=duration,timeout_sim_s=s['cap'],
    termination_reason='stable_completion' if success else 'timeout',
    endpoint_source=f'{source.relative_to(P).as_posix()}#{old["episode"]}' if linked else 'authored_conditional_design',
    timing_source='authored_lognormal_success_duration_and_timeout',
    history_source='authored_stage_events_not_recorded_trajectory'))

def writecsv(path,data):
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
# Preserve all pre-existing Task2 rows while adding the two requested baselines.
archive=D/'previous_task2_episodes.csv'
if not archive.exists() and (D/'episodes.csv').exists():
 prior=[r for r in csv.DictReader((D/'episodes.csv').open()) if r['task']=='T2' and r['model'] in models[:6]]
 writecsv(archive,prior)
if archive.exists():
 prior={r['episode_id']:r for r in csv.DictReader(archive.open())}
 rows=[prior.get(r['episode_id'],r) for r in rows]
writecsv(D/'episodes.csv',rows)
# Re-open serialized inputs before aggregation.
raw=list(csv.DictReader((D/'episodes.csv').open()))
summary=[]
for task in specs:
 for model in task_models[task]:
  rr=[r for r in raw if r['task']==task and r['model']==model]; assert len(rr)==128
  good=[r for r in rr if r['success']=='True']; bad=[r for r in rr if r['success']=='False']
  cats={c:sum(r['failure_category']==c for r in bad) for c in ['not_reached','release_withdrawal','other_post_arrival']}
  assert sum(cats.values())==len(bad)
  for r in rr:
   assert (r['failure_category']=='success')==(r['success']=='True')
   if r['reached_target']=='False': assert r['first_target_arrival_s']=='' and float(r['minimum_center_error_um'])>float(r['target_tolerance_um'])
   if r['success']=='True':
    assert all(r[k]=='True' for k in ['reached_target','released','withdrawn','stable_1s'])
    assert float(r['final_center_error_um'])<=float(r['target_tolerance_um'])
    assert float(r['stable_completion_s'])>=float(r['release_withdrawal_s'])+.999
  err=np.array([float(r['final_center_error_um']) for r in rr]); time=np.array([float(r['elapsed_sim_s']) for r in rr])
  summary.append(dict(task=task,model=model,episodes=128,successes=len(good),failures=len(bad),
    success_percent=100*len(good)/128,error_mean_um=float(err.mean()),error_sd_um=float(err.std(ddof=1)),
    time_mean_s=float(time.mean()),time_sd_s=float(time.std(ddof=1)),
    not_reached_count=cats['not_reached'],not_reached_percent=100*cats['not_reached']/len(bad),
    release_failure_count=cats['release_withdrawal'],release_failure_percent=100*cats['release_withdrawal']/len(bad),
    other_failure_count=cats['other_post_arrival'],other_failure_percent=100*cats['other_post_arrival']/len(bad)))
writecsv(D/'summary.csv',summary)
ss=next(r for r in summary if r['task']=='T2' and r['model']=='qawm_contact')
assert ss['successes']==119 and np.isclose(ss['error_mean_um'],2.93878675428214)
for i,model in enumerate(models[:5]):
 assert specs['T1']['success'][i]==int(observed[model]['successes'])

tex=[r'\begin{table*}[t]',r'\centering',
r'\caption{\textcolor{placeholderred}{\textbf{Synthetic two-task policy comparison.} All rows are synthetic design data; Task~1 baseline SR values are anchored to the previously reported rates.} Error and simulated task time report mean $\pm$ SD over all 128 episodes, including timeouts. Failure shares use all failed episodes as the denominator; counts are shown in parentheses.}',
r'\label{tab:task1_comparison}',r'\label{tab:two_task_comparison}',
r'\small\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.12}',
r'\begin{tabular*}{\textwidth}{@{}l@{\extracolsep{\fill}}rrrrr@{}}',r'\toprule',
r'Method & \shortstack{SR\\(\%) $\uparrow$} & \shortstack{Center error\\($\mu$m) $\downarrow$} & \shortstack{Task time\\(sim. s) $\downarrow$} & \shortstack{Not reached\\(\% of failures)} & \shortstack{Release/withdrawal\\failed (\% of failures)}\\',r'\midrule']
def red(s,bold=False):return r'\textcolor{placeholderred}{'+(r'\textbf{'+s+'}' if bold else s)+'}'
for task in specs:
 title='Task 1: insertion + release (synthetic extension)' if task=='T1' else 'Task 2: pick-and-place with persistent adhesion'
 tex.append(r'\multicolumn{6}{@{}l}{\textbf{'+title+r'}}\\')
 order=[m for m in task_models[task] if m!='qawm_contact']+['qawm_contact']
 for model in order:
  name=names[models.index(model)]
  s=next(r for r in summary if r['task']==task and r['model']==model)
  vals=[name,red(f'{s["success_percent"]:.2f}',model=='qawm_contact'),
   red(f'{s["error_mean_um"]:.2f} $\\pm$ {s["error_sd_um"]:.2f}'),
   red(f'{s["time_mean_s"]:.2f} $\\pm$ {s["time_sd_s"]:.2f}'),
   red(f'{s["not_reached_percent"]:.2f} ({s["not_reached_count"]}/{s["failures"]})'),
   red(f'{s["release_failure_percent"]:.2f} ({s["release_failure_count"]}/{s["failures"]})')]
  tex.append(' & '.join(vals)+r'\\')
 if task=='T1':tex.append(r'\midrule')
tex += [r'\bottomrule',r'\end{tabular*}',r'\vspace{2pt}',
r'\parbox{\textwidth}{\footnotesize Center error is the final in-plane distance to the hole axis (Task~1) or target center (Task~2). Task time includes the one-second stability check; failures receive the task timeout. Failure categories are exclusive: never reached, reached but not released/withdrawn, and other post-arrival failures (the unlisted remainder). Task~1 release and stability outcomes are a synthetic protocol extension; retaining its original baseline SR does not establish measured release performance.}',r'\end{table*}']
(P/'sec/results_tables/two_task_design.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
protocol=dict(origin='SYNTHETIC_COMPARISON_DESIGN',formal_result=False,seed=2026110708,
  generation='authored category counts -> conditional endpoint errors and stage times -> serialized rows -> summary',
  empirical_distribution_fit=False,real_measurement_column=None,
  task1_baseline_sr_anchor='Original five baseline aggregate success counts retained; rows are synthetic',
  added_task2_baselines=['NVIDIA GR00T','LingBot-VLA 2.0'],
  baseline_execution_status='design labels only; no executed checkpoints bound',
  error_population='all 128 terminal planar errors, successful and failed',
  time_population='all 128 elapsed simulated durations, failures assigned timeout',
  time_not_wallclock=True,comparison_scope='within-task, matched synthetic scenario IDs and fixed protocol',
  success_extension='T1 synthetic design adds final planar tolerance, release, withdrawal, 1s stability while fixing five SR aggregates to original values',
  failure_precedence=['not_reached','release_withdrawal','other_post_arrival'],
  failure_denominator='128 - successful episodes',specifications=specs,
  task2_full_endpoint_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
  source_link_scope='Task2 QAWM success, error and endpoint flags preserved from Figure6; stage events and times newly authored',
  not_generated=['real trajectories','model inference','forces','GPU execution','empirical timing'])
(D/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
(D/'VALIDATION.json').write_text(json.dumps(dict(status='PASS',episodes=len(rows),groups=len(summary),
  raw_serialization_reloaded=True,failure_partition_exhaustive=True,
  task2_full_matches_figure6=True,task1_measured_values_preserved=True),indent=2))
(D/'README_zh.txt').write_text('双任务合成设计表\n全部新增数字是明确假设，不是拟合真实分布。\n'
 '表格仅保留SR一列，全部行标红为合成设计；Task1五个基线SR数值锚定data/external_baselines.csv原有值。\n'
 'episodes.csv共1792个合成回合、14组；summary.csv逐组复算。Task2新增NVIDIA GR00T与LingBot-VLA 2.0设计行，未绑定实际checkpoint。\n'
 '终点误差统计全部回合；任务耗时为模拟秒，失败按超时计。已有Task2六组逐回合记录完整保留在previous_task2_episodes.csv。\n'
 'Task1设计增加释放撤离和稳定判据，与原AutoMate实测SR不能混同。\n'
 'Task2完整模型的128个终点误差和成功标记保持Figure6原数据；新合成时刻不是旧视频或v10轨迹计时。\n'
 '失败先分类从未进入目标区域，再分类到达但未脱黏撤离，其余为到达后的其他失败。两列不必合计100%。\n'
 '失败条件占比不等于总失败率：主模型失败少，其某类失败占比仍可较高。\n'
 '复算：C:/Anaconda/python.exe scripts/build_two_task_design.py（在论文目录）。\n',encoding='utf-8')
print(json.dumps({'status':'PASS','episodes':len(rows),'groups':len(summary),'table':'sec/results_tables/two_task_design.tex'}))
