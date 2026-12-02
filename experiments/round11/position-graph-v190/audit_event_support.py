"""Read-only accounting of the actual RGB attachment supervision in commits."""
from pathlib import Path
import hashlib, json
import torch
D=Path(__file__).resolve().parent;B=D.parent;F=B/'rigid-position600-v182'
torch.set_num_threads(1)
manifest=B/'full-task-fixed10-matched-v1/events/manifest.json'
contract=json.loads(manifest.read_text());episodes={};dataset=[]
for e in contract['episodes']:
    p=manifest.parent/e['shard'];assert hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256']
    x=torch.load(p,map_location='cpu',weights_only=True)
    episodes[e['episode_id']]=x
    target,mask=x['attachment_target'],x['attachment_mask']
    dataset.append(dict(episode=e['episode_id'],positive_visible_any_finger=int(((target>.5)&(mask>0)).sum()),
                        negative_visible_any_finger=int(((target<=.5)&(mask>0)).sum())))
variants={}
for variant in ['M0','A2','A1','A3']:
    p=F/'runs'/variant/'H1/training.jsonl'
    if not p.exists():continue
    rows=[]
    for line in p.read_text().splitlines():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if r.get('optimizer_committed'):rows.append(r)
    positive=negative=unknown=0
    positive_updates=0
    for r in rows:
        found=False
        for episode,start in zip(r['episode_id'],r['frame_or_start']):
            # batch_windows starts at original_start, with burn_in=3; H1 event
            # is the transition at original_start+3, not the next image index.
            x=episodes[episode];i=int(start)+3
            mask=x['attachment_mask'][i,0,0];target=x['attachment_target'][i,0,0]
            if mask<=0:unknown+=1
            elif target>.5:positive+=1;found=True
            else:negative+=1
        positive_updates+=found
    variants[variant]=dict(committed_updates=len(rows),positive_any_finger_instances=positive,
                            negative_any_finger_instances=negative,masked_unknown_instances=unknown,
                            commits_with_positive_any_finger_supervision=positive_updates)
result=dict(schema='qawm-RGB-contact-supervision-actual-commit-audit-v190',
            events_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            supervision=contract['attachment_semantics'],no_simulator_truth_used=True,
            individual_edge_positive_labels_cannot_be_inferred_from_bag_labels=True,
            dataset=dataset,variants=variants,training_modified=False)
(D/'RGB_ATTACHMENT_SUPPORT.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
