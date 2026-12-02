from pathlib import Path
import argparse,gzip,json
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('index',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
index=json.loads((D/'INDEX.json').read_text());matches=[x for x in index if x['archive']==f'records/{a.variant}.jsonl.gz'];assert 0<=a.index<len(matches)
with gzip.open(D/matches[a.index]['archive'],'rt',encoding='utf-8') as f:e=next(json.loads(s) for i,s in enumerate(f) if i==a.index)
a.out.mkdir(parents=True,exist_ok=False)
for name,key in [('episode.json','endpoint'),('termination_record.json','termination'),('context.json','context')]:
 v=dict(e[key],data_origin=e['data_origin'],formal_result=False)
 (a.out/name).write_text(json.dumps(v,indent=2),encoding='utf-8')
native=a.out/'native';native.mkdir()
with (native/'vdw_trace.jsonl').open('w',encoding='utf-8') as f:
 for row in e['diagnostic_rows']:
  f.write(json.dumps(row)+'\n');(native/f'private-control-{row["step"]:03d}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
(a.out/'RECONSTRUCTED_ORIGIN.json').write_text(json.dumps(dict(origin=e['data_origin'],episode_id=e['episode_id'],execution_bindings=e['execution_bindings']),indent=2),encoding='utf-8')
print(a.out)
