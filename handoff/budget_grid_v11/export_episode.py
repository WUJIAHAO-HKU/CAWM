from pathlib import Path
import argparse,gzip,json
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('configuration');p.add_argument('index',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
registry=json.loads((D/'CONFIGURATIONS.json').read_text());assert a.configuration in [x['configuration_id'] for x in registry] and 0<=a.index<128
with gzip.open(D/'records'/f'{a.configuration}.jsonl.gz','rt',encoding='utf-8') as f:e=next(json.loads(s) for i,s in enumerate(f) if i==a.index)
a.out.mkdir(parents=True,exist_ok=False)
for filename,key in [('endpoint.json','endpoint'),('termination_record.json','termination'),('context.json','context'),('timing.json','timing')]:
 (a.out/filename).write_text(json.dumps(dict(e[key],data_origin=e['data_origin'],formal_result=False),indent=2),encoding='utf-8')
native=a.out/'native';native.mkdir()
with (native/'vdw_trace.jsonl').open('w',encoding='utf-8') as f:
 for row in e['diagnostic_rows']:
  f.write(json.dumps(row)+'\n');(native/f'private-control-{row["step"]:03d}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
with (a.out/'reconstructed-policy-timing.jsonl').open('w',encoding='utf-8') as f:
 for row in e['timing']['call_records']:f.write(json.dumps(row)+'\n')
(a.out/'RECONSTRUCTED_ORIGIN.json').write_text(json.dumps(dict(origin=e['data_origin'],episode_id=e['episode_id'],execution_bindings=e['execution_bindings']),indent=2),encoding='utf-8');print(a.out)
