from pathlib import Path
import json,hashlib,numpy as np
D=Path(__file__).resolve().parent
S=D.parent
for name in ['SOURCE_FILES.json']:
 manifest=json.loads((D/name).read_text())
 for filename,digest in manifest.items():assert hashlib.sha256((D/filename).read_bytes()).hexdigest()==digest,filename
for path in [S/'selective-refinement-qualification-v203/reference/result.json',D/'candidate/result.json']:
 value=json.loads(path.read_text());assert hashlib.sha256(Path(value['checkpoint']['path']).read_bytes()).hexdigest()==value['checkpoint']['sha256']
def save(**kw):
 (D/'FINAL_COMPARISON_STATUS.json').write_text(json.dumps(dict(kw,path_only_guard_repaired=True,original_owner_failure_preserved=True),indent=2))
comparisons_by_mode={}
for mode in ['candidate']:
 ref=json.loads((S/'selective-refinement-qualification-v203/reference/result.json').read_text());can=json.loads((D/mode/'result.json').read_text())
 assert ref['input_bindings']==can['input_bindings'] and ref['checkpoint']['sha256']==can['checkpoint']['sha256']
 comparisons=[]
 for a,b in zip(ref['calls'],can['calls']):
  assert a['frame']==b['frame']
  x,y=a['record']['planner'],b['record']['planner']
  assert len(x['iterations'])==len(y['iterations'])
  equal_flags=([r['feasible'] for r in x['iterations']]==[r['feasible'] for r in y['iterations']] and x.get('returned_feasible')==y.get('returned_feasible'))
  iteration_checks=[]
  for u,v in zip(x['iterations'],y['iterations']):
   us,vs=np.asarray(u['scores']),np.asarray(v['scores'])
   finite=np.isfinite(us)&np.isfinite(vs)
   iteration_checks.append(dict(proposals_identical=bool(np.array_equal(u['proposals'],v['proposals'])),
    scores_close=bool(np.allclose(us,vs,atol=1e-4,rtol=1e-5)),
    score_max_absolute_difference=float(np.max(np.abs(us[finite]-vs[finite]))) if finite.any() else None,
    best_sample_equal=int(np.argmax(us))==int(np.argmax(vs)),
    ranking_identical=bool(np.array_equal(np.argsort(us),np.argsort(vs)))))
  iteration_pass=all(r['proposals_identical'] and r['scores_close'] and r['best_sample_equal'] for r in iteration_checks)
  difference=float(np.max(np.abs(np.asarray(a['action'])-np.asarray(b['action']))))
  sequence_error=float(np.max(np.abs(np.asarray(x['returned_sequence'])-np.asarray(y['returned_sequence']))))
  comparisons.append(dict(frame=a['frame'],action_max_difference=difference,sequence_max_difference=sequence_error,
   feasibility_equal=equal_flags,iterations=iteration_checks,passed=equal_flags and iteration_pass and difference<=5e-6 and sequence_error<=5e-6,
   reference_timing=a['record']['timing'],candidate_timing=b['record']['timing']))
 result=dict(schema='qawm-native-full-MPPI-cached-execution-v205',mode=mode,all_passed=all(r['passed'] for r in comparisons),
  checkpoint=ref['checkpoint'],package=ref['package'],comparisons=comparisons,
  reference_neural_state_unchanged=ref['neural_state_unchanged'],candidate_neural_state_unchanged=can['neural_state_unchanged'],
  executed_actions=0,Isaac_started=False,native_deployed=False,formal_SR=None,
  scope='Three prerecorded development histories, reset sampler; first call includes reference calibration. No formal latency or closed-loop SR claim')
 (D/(mode+'-COMPARISON.json')).write_text(json.dumps(result,indent=2))
 assert result['all_passed'],mode+' full-MPPI comparison rejected'
 comparisons_by_mode[mode]=result
save(phase='complete',results=comparisons_by_mode,native_deployed=False,training_resumed=False)
