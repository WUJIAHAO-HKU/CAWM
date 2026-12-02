"""Snapshot committed scalar losses, with immutable source hashes and raw archives."""
from pathlib import Path
import sys,json,shlex,gzip,base64,hashlib
L=Path(__file__).resolve().parent
from transfer_public_targets import connection
from transfer_completed_native import execute
CODE=r'''
from pathlib import Path
import json,hashlib,time,gzip,base64,math
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');D=Path('/opt/qawm-contact/round11/continuation600-v175')
snap=Path('/opt/qawm-contact/round11')/('training-curves-v179-'+str(int(time.time())));snap.mkdir()
r=dict(epoch=time.time(),snapshot_dir=str(snap),float={},qat=[],sources=[],protocols={})
def read_log(p,label):
 raw=p.read_bytes();complete=raw[:raw.rfind(b'\n')+1]
 target=snap/(label+'.jsonl.gz');target.write_bytes(gzip.compress(complete))
 receipt=dict(path=str(p),bytes=len(complete),sha256=hashlib.sha256(complete).hexdigest(),raw_archive=str(target),partial_tail_bytes=len(raw)-len(complete))
 r['sources'].append(receipt)
 rows=[json.loads(line) for line in complete.splitlines() if line.strip()]
 proto=p.parent/'protocol.json';content=proto.read_bytes();r['protocols'][label]=json.loads(content)
 (snap/(label+'-protocol.json')).write_bytes(content)
 receipt['protocol_sha256']=hashlib.sha256(content).hexdigest()
 return rows,r['protocols'][label]
for v in ['M0','A1','A2','A3']:
 out=[]
 for origin,root in [('base300',N),('continue600',D)]:
  for h in ['H1','H5','H10']:
   p=root/'runs'/v/h/'training.jsonl'
   if not p.exists():continue
   rows,protocol=read_log(p,v+'-'+h+'-'+origin)
   for row in rows:
    if not row.get('optimizer_committed'):continue
    terms=row['stats']['terms'];weights=dict(protocol['loss_weights']);weights['raw_neural_CAD_nonpenetration']=row['geometry_weight']
    assert set(terms)==set(weights)
    out.append(dict(variant=v,H=int(h[1:]),phase_update=row['phase_updates_after'],global_update=row['total_optimizer_steps'],origin=origin,
     weighted_total=sum(terms[k]*weights[k] for k in terms),**terms))
 out.sort(key=lambda x:x['global_update'])
 for i,row in enumerate(out,1):row['new_update']=i
 r['float'][v]=out
for origin,p in [('base',N/'QAT-fixed10-v44/fit/training.jsonl'),('continue',D/'qat-fit/training.jsonl')]:
 if not p.exists():continue
 rows,protocol=read_log(p,'QAT-'+origin)
 for row in rows:
  if 'components' not in row or 'actual_paired_optimizer_updates' not in row:continue
  parts=[]
  for c in row['components']:
   item={k:c[k] for k in ['recipe','profile','kind','loss','loss_coefficient']}
   if c['kind']=='task':
    terms=c['full_task']['terms'];weights=protocol['task_loss_weights'];assert set(terms)==set(weights)
    item.update(base_task=sum(weights[k]*terms[k] for k in terms),terms=terms,teacher_consistency=c.get('teacher_consistency',{}))
   elif c['kind']=='ranking':
    item['ranking_metadata']={k:v for k,v in c.items() if isinstance(v,(float,int,bool,str)) and k not in item}
   parts.append(item)
  r['qat'].append(dict(update=row['actual_paired_optimizer_updates'],H=row['H'],origin=origin,parts=parts))
r['epoch_end']=time.time()
raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode();(snap/'CURVES_SNAPSHOT.json.gz').write_bytes(gzip.compress(raw))
print(base64.b64encode(gzip.compress(raw)).decode())
'''
if __name__=='__main__':
 out=L/'training-curves-v179';out.mkdir(exist_ok=True)
 c=connection('10.103.9.37',50791)
 try:
  encoded=execute(c,'python3 -c '+shlex.quote(CODE),timeout=80).strip()
  compressed=base64.b64decode(encoded);raw=gzip.decompress(compressed)
  (out/'CURVES_SNAPSHOT.json.gz').write_bytes(compressed);(out/'CURVES_SNAPSHOT.json').write_bytes(raw)
  r=json.loads(raw);print(json.dumps(dict(snapshot=r['snapshot_dir'],float_records={v:len(x) for v,x in r['float'].items()},QAT_records=len(r['qat']),source_logs=len(r['sources']),sha256=hashlib.sha256(raw).hexdigest())))
 finally:c.close()
