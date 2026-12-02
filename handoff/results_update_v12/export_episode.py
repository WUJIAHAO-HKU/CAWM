from pathlib import Path
import argparse,json,gzip
D=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('episode_id');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
index=json.loads((D/'EPISODE_INDEX.json').read_text());row=next(x for x in index if x['episode_id']==a.episode_id)
with gzip.open(D/row['archive'],'rt',encoding='utf-8') as f:
 for i,line in enumerate(f):
  if i==row['record_line']:e=json.loads(line);break
a.out.mkdir(parents=True,exist_ok=False)
def dump(n,x):(a.out/n).write_text(json.dumps(x,indent=2),encoding='utf-8')
dump('episode_summary.json',e['episode_result']);dump('RECONSTRUCTED_ORIGIN.json',{k:e[k] for k in ['data_origin','formal_result','compatibility','execution_bindings']})
dump('stage_events.json',e['episode_result']['stage_events_s'])
if 'diagnostic_rows' in e:
 for n,k in [('endpoint.json','native_endpoint'),('context.json','context'),('termination_record.json','termination')]:dump(n,e[k])
 (a.out/'native').mkdir()
 with (a.out/'native/vdw_trace.jsonl').open('w') as f:
  for r in e['diagnostic_rows']:f.write(json.dumps(r)+'\n')
print(a.out)
