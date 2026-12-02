"""Snapshot actual committed losses; preserve repaired and old-QAT lineages."""
from pathlib import Path
import sys,json,shlex,gzip,base64,hashlib
L=Path(__file__).resolve().parent
from transfer_public_targets import connection
from transfer_completed_native import execute
CODE=r'''
from pathlib import Path
import json,hashlib,time,gzip,base64
B=Path('/opt/qawm-contact/round11');N=B/'fixed10-grasp-repaired-v2';F=B/'rigid-position600-v182';OLD=B/'continuation600-v175';Q=B/'qat-rigid600-v184'
snap=B/('training-curves-v198-'+str(int(time.time())));snap.mkdir()
r=dict(epoch=time.time(),snapshot_dir=str(snap),float={},qat=[],new_qat=[],sources=[],protocols={},new_qat_status=json.loads((Q/'OWNER_STATUS.json').read_text()))
def log(p,label):
 raw=p.read_bytes();complete=raw[:raw.rfind(b'\n')+1];target=snap/(label+'.jsonl.gz');target.write_bytes(gzip.compress(complete))
 receipt=dict(path=str(p),bytes=len(complete),sha256=hashlib.sha256(complete).hexdigest(),raw_archive=str(target),partial_tail_bytes=len(raw)-len(complete))
 r['sources'].append(receipt);content=(p.parent/'protocol.json').read_bytes();protocol=json.loads(content)
 r['protocols'][label]=protocol;(snap/(label+'-protocol.json')).write_bytes(content);receipt['protocol_sha256']=hashlib.sha256(content).hexdigest()
 return [json.loads(x) for x in complete.splitlines() if x.strip()],protocol
for variant in ['M0','A1','A2','A3']:
 out=[]
 for origin,root in [('base300',N),('repaired600',F)]:
  for h in [1,5,10]:
   p=root/'runs'/variant/('H'+str(h))/'training.jsonl'
   if not p.exists():continue
   rows,protocol=log(p,variant+'-H'+str(h)+'-'+origin)
   for row in rows:
    if not row.get('optimizer_committed'):continue
    terms=row['stats']['terms'];weights=dict(protocol['loss_weights']);weights['raw_neural_CAD_nonpenetration']=row['geometry_weight']
    assert set(terms)==set(weights)
    out.append(dict(variant=variant,H=h,phase_update=row['phase_updates_after'],global_update=row['total_optimizer_steps'],origin=origin,weighted_total=sum(terms[k]*weights[k] for k in terms),**terms))
 out.sort(key=lambda x:x['global_update'])
 for i,row in enumerate(out,1):row['new_update']=i
 r['float'][variant]=out
def qat(p,origin,target):
 if not p.exists():return
 rows,protocol=log(p,'QAT-'+origin)
 for row in rows:
  if 'components' not in row or 'actual_paired_optimizer_updates' not in row:continue
  parts=[]
  for c in row['components']:
   item={k:c[k] for k in ['recipe','profile','kind','loss','loss_coefficient']}
   if c['kind']=='task':
    terms=c['full_task']['terms'];weights=protocol['task_loss_weights'];assert set(terms)==set(weights)
    item.update(base_task=sum(weights[k]*terms[k] for k in terms),terms=terms,teacher_consistency=c.get('teacher_consistency',{}))
   elif c['kind']=='ranking':item['ranking_metadata']={k:v for k,v in c.items() if isinstance(v,(float,int,bool,str)) and k not in item}
   parts.append(item)
  target.append(dict(update=row['actual_paired_optimizer_updates'],H=row['H'],origin=origin,parts=parts))
qat(N/'QAT-fixed10-v44/fit/training.jsonl','old-base',r['qat'])
qat(OLD/'qat-fit/training.jsonl','old-continuation',r['qat'])
qat(Q/'fit/training.jsonl','repaired600-teacher',r['new_qat'])
r['epoch_end']=time.time();raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode();compressed=gzip.compress(raw);(snap/'CURVES_SNAPSHOT.json.gz').write_bytes(compressed)
print(base64.b64encode(compressed).decode())
'''
if __name__=='__main__':
 out=L/'training-curves-v198';out.mkdir(exist_ok=True)
 c=connection('10.103.9.37',50791)
 try:
  encoded=execute(c,'python3 -c '+shlex.quote(CODE),timeout=80).strip();compressed=base64.b64decode(encoded);raw=gzip.decompress(compressed)
  (out/'CURVES_SNAPSHOT.json.gz').write_bytes(compressed);(out/'CURVES_SNAPSHOT.json').write_bytes(raw)
  r=json.loads(raw);print(json.dumps(dict(snapshot=r['snapshot_dir'],float_records={v:len(x) for v,x in r['float'].items()},old_QAT_records=len(r['qat']),new_QAT_records=len(r['new_qat']),source_logs=len(r['sources']),sha256=hashlib.sha256(raw).hexdigest())))
 finally:c.close()
