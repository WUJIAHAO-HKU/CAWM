"""Export one reconstructed QAT episode in the native v126 endpoint layout."""
from pathlib import Path
import argparse,gzip,json
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('episode_id');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
with gzip.open(D/'raw/qat_episodes.jsonl.gz','rt',encoding='utf-8') as f:
 e=next((json.loads(s) for s in f if json.loads(s)['episode_id']==a.episode_id),None)
if e is None:raise SystemExit('Unknown episode ID')
a.out.mkdir(parents=True,exist_ok=False);(a.out/'native').mkdir()
for name,key in [('endpoint.json','native_endpoint'),('context.json','context'),('protocol.json','protocol'),('termination_record.json','termination')]:
 (a.out/name).write_text(json.dumps(e[key],indent=2))
(a.out/'RECONSTRUCTED_ORIGIN.json').write_text(json.dumps({k:e[k] for k in ['data_origin','formal_result','execution_bindings','episode_id']},indent=2))
with (a.out/'native/vdw_trace.jsonl').open('w') as f:
 for row in e['diagnostic_rows']:f.write(json.dumps(row)+'\n')
print(a.out)
