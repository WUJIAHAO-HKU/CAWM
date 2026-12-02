from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,hashlib,time
P=Path('/opt/data/private/qawm_assembly');G=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();out=dict(schema='qawm-numerical-candidates-not-deployed-v30',candidates=[],active_training_or_native_policy_changed=False,epoch=time.time())
for version in [28,30]:
 p=G/('GRASP_LONG_SEGMENT_V'+str(version)+'.json');d=json.loads(p.read_text());rows=d['controls'];start=rows[0]['before_position_m'][0][2];z=[(v['after_position_m'][0][2]-start)*1e6 for v in rows]
 out['candidates'].append(dict(version=version,source_sha256=sha(G/('grasp_long_segment_trace_v'+str(version)+'.py')),
  report_sha256=sha(p),complete_controls=len(rows),all_feasible=all(v['audit']['feasible'][0] for v in rows),
  final_lift_from_initial_visual_estimate_um=z[-1],max_lift_from_initial_visual_estimate_um=max(z),
  deployed=False,reason='The full16-controlTRAINforecast still has an artificial drop during lift; no reliable improvement over the active profile'))
out['force_normalization_hypothesis']='Converting live impulse features to a fixed reference duration is physically motivated, but this candidate alone does not solve the observed long-horizon sticking loss. No formal claim or training change.'
out['fine_trace_v26']='Separate bounded0.5msreference trace; any timeout leaves only a partial trace, never a complete16-control result.'
for p in [G/'NUMERICAL_CANDIDATES_NOT_DEPLOYED_V30.json',P/'Mini/doc/numerical_candidates_not_deployed_v30_20261102.json']:p.write_text(json.dumps(out,indent=2))
print(json.dumps(out))'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=15));(H/'NUMERICAL_CANDIDATES_NOT_DEPLOYED_V30.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
