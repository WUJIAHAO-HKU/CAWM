"""Freeze the shared public dataset and reward/visual sidecars for M0 and A2."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

BASE=Path('/opt/qawm-contact')
ROOT=BASE/'round11/matched-contact-campaign-v3'
INCOMING=BASE/'round11/contact-data-v3'
# The first two predeclared contact-exploration groups form the initial matched
# training version. Further groups are prepared separately, never silently
# inserted into a running comparison or mistaken for an independent test.
EXPECTED=[2026111105,2026111106]
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(1)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def link(src,dst):
    src,dst=Path(src),Path(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    try:os.link(src,dst)
    except OSError:shutil.copy2(src,dst)

def main():
    if (ROOT/'READY.json').exists():return
    if not all((INCOMING/str(seed)/'TERMINAL.json').exists() for seed in EXPECTED):
        raise RuntimeError('The predeclared collection cohort is not fully accounted for')
    admitted=[INCOMING/str(seed) for seed in EXPECTED if (INCOMING/str(seed)/'targets/TARGETS_READY.json').exists()]
    if len(admitted)<2:raise RuntimeError('Need at least two independently checked contact experience episodes')
    target=ROOT/'data'
    if target.exists():raise RuntimeError('Keep interrupted finalization for inspection; do not overwrite')
    dataset=target/'dataset';labels=target/'labels';rewards=target/'rewards'
    for p in (dataset,labels,rewards):p.mkdir(parents=True)
    old=BASE/'round7/b2-camera-data-v1'
    dm=read(old/'dataset/manifest.json');lm=read(old/'labels-v5-cadclip/manifest.json');rm=read(old/'rewards/manifest.json')
    de=[];le=[];re=[];qe=[]
    oldq={str(e['episode_id']):e for e in read(old/'dataset/transition-quality-mask.json')['episodes']}
    def add(dmanifest,lmanifest,rmanifest,root_data,root_labels,root_rewards,quality=None):
        label_index={str(e['episode_id']):e for e in lmanifest['episodes']}
        reward_index={str(e['episode_id']):e for e in rmanifest['episodes']}
        for e in dmanifest['episodes']:
            eid=str(e['episode_id']);label=label_index[eid];reward=reward_index[eid]
            if e['split']!='train':continue
            if any(str(v['episode_id'])==eid for v in de):raise RuntimeError('Duplicate reset group')
            for folder,entry,source in ((dataset,e,root_data),(rewards,reward,root_rewards)):
                if sha(source/entry['shard'])!=entry['sha256']:raise RuntimeError('Incoming public shard changed')
                link(source/entry['shard'],folder/entry['shard'])
            for name in ('shard','measurement_cache','report'):
                link(root_labels/label[name],labels/label[name])
            length=int(e.get('frame_count') or len(torch.load(root_data/e['shard'],map_location='cpu',weights_only=True)['observations']['rgb']))
            if quality is None:
                q=dict(episode_id=eid,source_shard_sha256=e['sha256'],transition_allowed=[True]*(length-1))
            else:q=quality[eid]
            de.append(e);le.append(label);re.append(reward);qe.append(q)
    add(dm,lm,rm,old/'dataset',old/'labels-v5-cadclip',old/'rewards',oldq)
    attachments={}
    for p in admitted:
        incoming=read(p/'dataset/manifest.json');fitted=read(p/'targets/manifest.json');e=incoming['episodes'][0];eid=str(e['episode_id'])
        if incoming['full_native_condition_sha256']!=dm['full_native_condition_sha256'] or fitted['fitter_sha256']!=lm['fitter_sha256']:
            raise RuntimeError('Physical or visual-label algorithm conditions differ')
        raw=torch.load(p/'dataset'/e['shard'],map_location='cpu',weights_only=True)
        if len(raw['actions'])+1!=e['frame_count'] or len(raw['actions'])<4:raise RuntimeError('Bad safe-prefix length')
        # Reward sidecars export the same environment scalar formula only.
        rn='episode-'+eid+'-rewards.pt';link(p/'targets/scalar-rewards.pt',p/'targets'/rn)
        rmeta=dict(episodes=[dict(episode_id=eid,split='train',source_shard_sha256=e['sha256'],shard=rn,sha256=sha(p/'targets'/rn))])
        add(incoming,fitted,rmeta,p/'dataset',p/'targets',p/'targets')
        attachments[eid]=torch.load(p/'targets/visual-attachment.pt',map_location='cpu',weights_only=True)
    merged=dict(dm,episodes=de,training_authorized=True,source_admission='Versioned valid random transitions; unsafe endpoints excluded, failed attempts retained',
                predeclared_contact_attempts=EXPECTED,contact_attempts_admitted=[int(p.name) for p in admitted],
                successful_action_demonstrations=False,formal_task_success=None)
    save(dataset/'manifest.json',merged);dataset_sha=sha(dataset/'manifest.json')
    save(dataset/'transition-quality-mask.json',dict(schema='qawm-transition-quality-mask-v1',source_dataset_manifest_sha256=dataset_sha,
         input_to_model=False,purpose='full-rate physical sanity curation only',episodes=qe))
    save(labels/'manifest.json',dict(lm,episodes=le,source_dataset_manifest_sha256=dataset_sha,full_native_condition_sha256=merged['full_native_condition_sha256']))
    # Reuse the established public RGB/CAD event writer. Contact truth is not
    # substituted for unresolved labels. The extra attachment bag stays weak.
    sys.path[:0]=[str(ROOT/'source'),str(BASE/'source-v4-kernel5'),str(BASE/'round5/integrated-release-v6'),str(BASE/'round7/online-rgb-support-cadclip-v5')]
    code=BASE/'round9/contact-rich-local-fit-v2/generate_weak_events.py'
    spec=importlib.util.spec_from_file_location('current_rgb_events',code);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.generate(dataset/'manifest.json',labels/'manifest.json',dataset/'transition-quality-mask.json',target/'events',
                    BASE/'round7/online-rgb-support-cadclip-v5/declared-robot-colliders.json')
    em=read(target/'events/manifest.json')
    for e in em['episodes']:
        path=target/'events'/e['shard'];values=torch.load(path,map_location='cpu',weights_only=True);n=len(values['event_target'])
        values['attachment_target']=torch.zeros(n,3,3);values['attachment_mask']=torch.zeros(n,3,3)
        if str(e['episode_id']) in attachments:
            a=attachments[str(e['episode_id'])]
            values['attachment_target'][:,0,0]=a['attachment_target']
            values['attachment_mask'][:,0,0]=a['attachment_mask'].float()*a['attachment_confidence']
        torch.save(values,path);e['sha256']=sha(path)
    em['visual_attachment_semantics']='weight0.5 causal ANY-finger visual co-motion bag; unknown finger identities retained'
    save(target/'events/manifest.json',em)
    save(rewards/'manifest.json',dict(rm,source_dataset_manifest_sha256=dataset_sha,episodes=re,
                                     reward_contract_sha256=sha(ROOT/'campaign/reward_contract.json'),
                                     original_failure_and_initialization_metadata_retained=True))
    contract=read(ROOT/'campaign/training_protocol.json')
    contract['data']['training']=[str(e['episode_id']) for e in de]
    contract['contact_data_finalization_required']=False
    save(ROOT/'campaign/training_protocol.json',contract)
    from joint_data import PublicJointEpisodes
    bindings={k:dict(path=str(p),sha256=sha(p)) for k,p in
              [('dataset',dataset/'manifest.json'),('labels',labels/'manifest.json'),('quality',dataset/'transition-quality-mask.json'),
               ('events',target/'events/manifest.json'),('rewards',rewards/'manifest.json')]}
    data=PublicJointEpisodes(bindings['dataset']['path'],bindings['dataset']['sha256'],bindings['labels']['path'],bindings['labels']['sha256'],
        bindings['quality']['path'],bindings['quality']['sha256'],events=bindings['events']['path'],event_sha=bindings['events']['sha256'],
        reward_sidecar=bindings['rewards']['path'],reward_sha=bindings['rewards']['sha256'])
    save(ROOT/'READY.json',dict(phase='ready',bindings=bindings,readiness=data.readiness(),
         source_manifest_sha256=sha(ROOT/'source/source-manifest.json'),train_ids=contract['data']['training'],
         complete_architecture_preserved=True,matched_fresh_main_and_ablation=True,legacy_repair_stage_required=False))

if __name__=='__main__':main()
