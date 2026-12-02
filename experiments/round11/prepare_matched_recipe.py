"""Prepare one fresh, matched main/ablation/QAT source and campaign version.

No existing checkpoint is rebound or relabeled. Data IDs are finalized only
after the new public training cohort has been prepared and checksummed.
"""
from pathlib import Path
import hashlib
import json
import shutil

BASE = Path('/opt/qawm-contact')
OUT = BASE / 'round11/matched-contact-campaign-v3'
if OUT.exists():
    raise RuntimeError('Do not overwrite a campaign version')
source = OUT / 'source'
source.mkdir(parents=True)
parent = BASE / 'round10/formal-fast-joint-v1'
for p in parent.iterdir():
    if p.is_file() and p.suffix in ('.py', '.json', '.md'):
        shutil.copy2(p, source / p.name)
# A weak visual co-motion bag avoids claiming which subpixel finger contact
# occurred. All neural modules and tensor dimensions remain unchanged.
p = source / 'joint_data.py'
s = p.read_text(encoding='utf-8-sig')
s = s.replace("EVENT_FIELDS={'event_target','event_mask','event_confidence'}",
              "EVENT_FIELDS={'event_target','event_mask','event_confidence','attachment_target','attachment_mask'}")
s = s.replace("return dict(event_sidecar_supplied=self.event_manifest is not None,splits=counts,",
              "return dict(event_sidecar_supplied=self.event_manifest is not None,splits=counts,")
p.write_text(s)
p = source / 'joint_losses.py'
s = p.read_text()
s += '''\n\ndef visual_attachment_bag_loss(logits, target, mask):
    # ANY-finger visual attachment evidence; no left/right truth assignment.
    any_finger = 1 - torch.sigmoid(-logits[:, :2, 0]).prod(-1)
    loss = F.binary_cross_entropy(any_finger.clamp(1e-6, 1-1e-6), target[:, 0, 0], reduction='none')
    return masked_mean(loss, mask[:, 0, 0])[0]
'''
p.write_text(s)
p = source / 'joint_objective.py'
s = p.read_text()
s = s.replace('event_loss,MEASUREMENT_SIGMA_PX', 'event_loss,visual_attachment_bag_loss,MEASUREMENT_SIGMA_PX')
needle = "        values['visible_events'].append(eloss)"
assert needle in s
s = s.replace(needle, "        eloss = eloss + .5 * visual_attachment_bag_loss(prediction.event_logits[:,k],take(ev['attachment_target'],frame+k).to(device),take(ev['attachment_mask'],frame+k).to(device)*valid[:,None,None])\n" + needle)
p.write_text(s)
manifest = dict(schema='qawm-full-architecture-matched-contact-source-v3',
                parent_source_manifest_sha256=hashlib.sha256((parent/'source-manifest.json').read_bytes()).hexdigest(),
                architecture='qawm-contact-full-neural-visual-graph-state-v5',
                neural_architecture_and_parameter_shapes_unchanged=True,
                auxiliary_supervision='weight0.5 causal visual ANY-finger co-motion bag; no simulator event labels',
                files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in source.iterdir() if p.is_file() and p.name!='source-manifest.json'})
(source/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
campaign=OUT/'campaign'
shutil.copytree(BASE/'round8/formal-fair-worldprior-campaign-v2/campaign',campaign)
p=campaign/'training_protocol.json'
contract=json.loads(p.read_text())
contract.pop('perception_repair',None)
contract['schema']='qawm-matched-contact-training-v3'
contract['data']['training']=[]
contract['contact_data_finalization_required']=True
contract['comparison_alignment']=dict(variants=['M0','A2'],seeds=[0,1,2],initialization='fresh own-variant own-seed random initialization',
    observation_grounding_updates=1000,grounding_effective_batch=16,joint_effective_batch=4,
    joint_motion_updates=dict(H1=100,H5=100,H10=100),QAT_updates_per_recipe=300,
    legacy_500_repair_not_required_for_either_variant=True,
    planning=dict(horizon=10,candidates=16,iterations=1,secondary_candidate_budget=32),
    neural_architecture='Full M0; only the registered A2 message-passing replacement differs',
    old_running_campaign='Preserved separate historical training; not silently pooled with fresh v3 comparisons')
contract['weak_visual_attachment_bag']=dict(weight=.5,semantics='causal visual any-finger attachment evidence; no per-finger contact truth label')
p.write_text(json.dumps(contract,indent=2)+'\n')
(OUT/'PREPARATION_STATUS.json').write_text(json.dumps(dict(phase='awaiting_new_training_dataset',
    training_started=False,source_manifest_sha256=hashlib.sha256((source/'source-manifest.json').read_bytes()).hexdigest(),
    complete_architecture_preserved=True,formal_results_available=False),indent=2))
print(OUT)
