from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
c=connection('10.103.9.37',50791)
try:
 code="from pathlib import Path;import json;D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1');p=D/'SNAPSHOT10.json';v=json.loads(p.read_text());v['full_native_condition_sha256']=json.loads((D/'DECLARED_PHYSICAL_CONDITION.json').read_text())['condition_sha256'];p.write_text(json.dumps(v,indent=2));print(json.dumps(json.loads((D/'DATA_PREPARATION_STATUS.json').read_text())))"
 print(execute(c,'python3 -c '+shlex.quote(code)))
finally:c.close()
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
 for a,b in [('M0-H5-success-priority-native-v1/run_H5_native_development_owner.py','fixed10-reference-native-owner.py'),
 ('M0-H5-success-priority-native-v1/package/diagnostic_policy.py','fixed10-reference-current-policy.py'),
 ('formal-nominal-final-reset-catalogue-v1/evaluation_protocol.json','fixed10-final-evaluation-protocol.json'),
 ('formal-nominal-final-reset-catalogue-v1/reset-contract.json','fixed10-final-reset-contract.json'),
 ('formal-nominal-final-reset-catalogue-v1/reset-catalogue.json','fixed10-final-reset-catalogue.json'),
 ('full-task-60substep-cohort-v3-io-recovery/worker0/plan.json','fixed10-native-600Hz-plan.json')]:
  s.get(R+'/'+a,str(H/b));print(b)
finally:s.close();c.close()
