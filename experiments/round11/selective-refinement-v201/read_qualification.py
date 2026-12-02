from pathlib import Path
import json,shlex,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from transfer_public_targets import connection
from transfer_completed_native import execute
version=sys.argv[1] if len(sys.argv)>1 else '203'
if version=='gpu4':
 host,port='10.103.9.37',50791
 root='/opt/qawm-contact/round11/selective-refinement-v201';status='GPU_QUALIFICATION_R4_STATUS.json'
else:
 assert version in ['203','204','205']
 host,port='219.223.181.7',25118
 root='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/selective-refinement-qualification-v'+version;status='OWNER_STATUS.json'
code='''from pathlib import Path
import json
D=Path(%r)
def read(p):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return None
r=dict(owner=read(D/%r),workers={p.parent.name:read(p) for p in D.glob('*/status.json')},proofs={p.name:read(p) for p in D.glob('*COMPARISON*.json')})
for p in D.glob('*.log'):
 if p.stat().st_size:r.setdefault('logs',{})[p.name]=p.read_text()[-1800:]
for p in D.glob('*/calls.json'):
 r[p.parent.name]=[dict(frame=x['frame'],action=x['action'],policy_ms=x['record']['timing']['policy_ms'],planning_ms=x['record']['timing']['planning_ms']) for x in read(p)]
print(json.dumps(r))
'''%(root,status)
c=connection(host,port)
try:raw=execute(c,'python3 -c '+shlex.quote(code),timeout=30)
finally:c.close()
r=json.loads(raw);(D/('QUALIFICATION_LIVE_'+version+'.json')).write_text(json.dumps(r,indent=2),encoding='utf-8')
summary={k:v for k,v in r.items() if k!='proofs'}
if summary.get('owner'):
 summary['owner']={k:v for k,v in summary['owner'].items() if k!='results'}
summary['proofs']={k:dict(all_passed=v.get('all_passed'),comparisons=[
 {name:x.get(name) for name in ['frame','action_max_difference','sequence_max_difference','feasibility_equal','passed']}
 for x in v.get('comparisons',[])]) for k,v in r['proofs'].items()}
print(json.dumps(summary,indent=2))
