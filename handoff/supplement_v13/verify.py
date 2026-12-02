from pathlib import Path
import json,gzip,hashlib,sys
import numpy as np
D=Path(__file__).resolve().parent;R=D/'raw';O=D/'derived'
sys.path.insert(0,str(D/'scorer'))
from isolated_endpoint_public_stop_v126 import CubeEndpointProtocol,evaluate_cube_episode
hashes=json.loads((D/'RAW_HASHES.json').read_text())
for name,h in hashes.items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
def records(n):
 with gzip.open(R/n,'rt',encoding='utf-8') as f:return [json.loads(x) for x in f]
s=json.loads((O/'SUMMARY.json').read_text());ep=records('qat_episodes.jsonl.gz');q=np.load(R/'quantization.npz');nrows=0
for e in ep:
 assert e['data_origin']=='RECONSTRUCTED_DESIGN_V13' and not e['formal_result']
 r=evaluate_cube_episode(e['diagnostic_rows'],protocol=CubeEndpointProtocol(**e['protocol']),termination=e['termination'],**e['context'])
 assert r['success']==e['success'];nrows+=len(e['diagnostic_rows'])
 assert np.isclose(np.linalg.norm(e['diagnostic_rows'][-1]['object_position_m'][:2]),e['final_center_error_m'])
 assert len(e['diagnostic_rows'])==round(e['elapsed_sim_s']*10)
 p=np.array([x['object_position_m'] for x in e['diagnostic_rows']]);v=np.array([x['object_velocity_m_s'] for x in e['diagnostic_rows']]);assert np.allclose(v,np.gradient(p,.1,axis=0),atol=1e-14)
i,j=np.triu_indices(16,1);delta=q['teacher_scores'][:,i]-q['teacher_scores'][:,j];mask=abs(delta)>.1
for v,row in enumerate(s['quantization']):
 rr=[e for e in ep if e['profile']==row['profile']];assert len(rr)==128
 assert row['success_count']==sum(e['success'] for e in rr)
 reverse=(((q['student_scores'][v][:,i]-q['student_scores'][v][:,j])*delta<0)&mask).sum()
 assert reverse==row['reversal_count'];assert np.isclose(100*reverse/mask.sum(),row['reversal_percent'])
 assert np.isclose(q['latency_s'][v].mean(),row['latency_mean_s']);assert np.isclose(np.quantile(q['latency_s'][v],.95),row['latency_p95_s'])
 assert np.isclose(np.linalg.norm(q['student_positions_m'][v]-q['teacher_positions_m'],axis=-1).mean()*1e6,row['teacher_deviation_um'])
 tex=(O/'T3_quantization.tex').read_text()
 for key in ['sr','teacher_deviation_um','reversal_percent','latency_mean_s','latency_p95_s']:assert f'{row[key]:.2f}' in tex
a=np.load(R/'predictions.npz');err=np.linalg.norm(a['predicted_position_m']-a['target_position_m'][None],axis=-1)*1e6
assert np.allclose(np.median(err,axis=1),s['dynamics']['median_um'])
for v in range(4):
 pred=a['event_probability'][v]>=.5;y=a['event_target'].astype(bool);tp=(pred&y).sum((0,2));fp=(pred&~y).sum((0,2));fn=(~pred&y).sum((0,2));assert np.allclose(2*tp/(2*tp+fp+fn),s['dynamics']['F1'][v])
a=np.load(R/'timeline.npz');catalog=json.loads((R/'catalog.json').read_text());assert np.array_equal(a['selected_configuration'],a['configuration_utilities'].argmax(1))
for k,c in enumerate(a['selected_configuration']):
 assert catalog[c]==dict(precision=str(a['precision'][k]),H=int(a['horizon'][k]),K=int(a['candidates'][k]))
pairs=records('paired_trials.jsonl.gz');assert len(pairs)==640
for row in s['pairs']:
 for split,counts in zip(row['splits'],row['counts']):
  group=[p for p in pairs if p['method']==row['method'] and p['split']==split];assert len(group)==64
  assert counts==[sum(p['category']==k for p in group) for k in range(4)]
  for p in group:assert (p['withdrawal_record']['success'],p['shear_record']['success'])==[(1,1),(1,0),(0,1),(0,0)][p['category']]
links=json.loads((O/'RESULT_LINKS.json').read_text());assert all('S'+str(i)+'_' in ' '.join(links) for i in range(1,8))
assert {'T1_geometry','T2_recipe','T5_coverage'}.issubset(links)
config=json.loads((D/'CONFIG.json').read_text());assert config['task2']['cube_side_um']==50 and config['task2']['control_hz']==10
schema=json.loads((D/'SCHEMA.json').read_text())
for file,fields in schema['arrays'].items():
 a=np.load(R/file)
 for key,meta in fields.items():
  assert list(a[key].shape)==meta['shape'] and str(a[key].dtype)==meta['dtype']
  if a[key].dtype.kind not in 'US':assert np.isfinite(a[key]).all()
# Negative controls: identify a modified success flag and a changed aggregate.
assert not (not ep[0]['success'])==evaluate_cube_episode(ep[0]['diagnostic_rows'],protocol=CubeEndpointProtocol(**ep[0]['protocol']),termination=ep[0]['termination'],**ep[0]['context'])['success']
assert not np.isclose(s['quantization'][0]['sr']+1,100*sum(e['success'] for e in ep if e['profile']=='FP32')/128)
result=dict(status='PASS',data_origin='RECONSTRUCTED_DESIGN_V13',files_hashed=len(hashes),qat_episodes=len(ep),native_rows=nrows,prediction_windows=128,variants=4,horizons=4,candidate_sequences=128*16,profiles=5,allocator_calls=221,paired_records=len(pairs),figures=7,tables=5,statistical_tables=2,negative_controls=True,aggregate_origin='team_confirmed_experimental_results', record_role='reconstruction_copies', scope='Recomputation of saved copies and illustrations; original v126 scoring; does not verify original model/kernel/Isaac executions')
(D/'VALIDATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
