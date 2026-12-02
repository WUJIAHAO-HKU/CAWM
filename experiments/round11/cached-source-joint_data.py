"""Checksummed public RGB episodes and image-space weak supervision only."""
from pathlib import Path
import hashlib,json
import torch
from Mini.contact_physics_v1.native_model.data import validate_shard

FIT_FIELDS={'com_projection_px','com_projection_visible','object_corners_px','object_corners_visible','fit_valid','marker_projection_px','marker_reference_valid'}
EVENT_FIELDS={'event_target','event_mask','event_confidence','attachment_target','attachment_mask'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def relative(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():raise ValueError('Invalid manifest-relative file')
    return path


def checked_manifest(path,expected):
    path=Path(path).resolve()
    if sha(path)!=expected:raise ValueError('Manifest SHA mismatch:'+str(path))
    return path,json.loads(path.read_text())


class PublicJointEpisodes:
    def __init__(self,data,data_sha,labels,label_sha,quality,quality_sha,*,events=None,event_sha=None,reward_sidecar=None,reward_sha=None,image_size=512):
        self.data,self.manifest=checked_manifest(data,data_sha)
        self.labels,self.label_manifest=checked_manifest(labels,label_sha)
        self.quality,self.quality_manifest=checked_manifest(quality,quality_sha)
        lm=self.label_manifest;qm=self.quality_manifest
        if self.manifest.get('information_condition')!='public_rgb_robot_calibrated_geometry':raise ValueError('Unexpected sensing contract')
        if self.manifest.get('truth_and_reset_pose_exported',True):raise ValueError('Public source must explicitly exclude truth/reset pose')
        if lm.get('ground_truth_used') is not False or lm.get('future_frames_used') is not False:raise ValueError('Fitter supervision must be current-RGB only')
        if lm.get('position_semantics')!='rgb_fitted_physical_center':raise ValueError('Visible gold centroid is not a COM target')
        if lm.get('source_dataset_manifest_sha256')!=data_sha or qm.get('source_dataset_manifest_sha256')!=data_sha:raise ValueError('Target/QA source binding mismatch')
        if qm.get('input_to_model') is not False:raise ValueError('Quality mask is curation, never model input')
        if lm.get('full_native_condition_sha256')!=self.manifest.get('full_native_condition_sha256'):raise ValueError('Physical condition mismatch')
        self.event_manifest=None;event_index={}
        self.reward_manifest=None;reward_index={}
        if reward_sidecar is not None:
            if not reward_sha:raise ValueError('Explicit scalar reward sidecar SHA required')
            self.reward_path,self.reward_manifest=checked_manifest(reward_sidecar,reward_sha)
            if self.reward_manifest.get('source_dataset_manifest_sha256')!=data_sha or self.reward_manifest.get('input_to_model') is not False:raise ValueError('Reward feedback source/input boundary mismatch')
            reward_index={str(e['episode_id']):e for e in self.reward_manifest['episodes']}
        if events is not None:
            if not event_sha:raise ValueError('Explicit event-manifest SHA required')
            self.event_path,self.event_manifest=checked_manifest(events,event_sha)
            em=self.event_manifest
            if em.get('source_dataset_manifest_sha256')!=data_sha or em.get('source_fit_manifest_sha256')!=label_sha:raise ValueError('Event source/fit binding mismatch')
            if em.get('ground_truth_used') is not False or em.get('future_frames_used') is not False:raise ValueError('Visible events may not use simulator or future truth')
            if em.get('edge_order')!=['LO','RO','OS'] or em.get('event_order')!=['contact','slip','visible_separation']:raise ValueError('Nine-event order mismatch')
            event_index={str(e['episode_id']):e for e in em['episodes']}
        li={str(e['episode_id']):e for e in lm['episodes']};qi={str(e['episode_id']):e for e in qm['episodes']}
        self.episodes=[];seen={};ids=set()
        for entry in self.manifest['episodes']:
            eid=str(entry['episode_id']);group=entry['reset_group'];split=entry['split']
            if eid in ids or (group in seen and seen[group]!=split):raise ValueError('Duplicate episode or reset-group leakage')
            ids.add(eid);seen[group]=split
            shard=relative(self.data.parent,entry['shard'])
            if sha(shard)!=entry['sha256']:raise ValueError('Public shard SHA mismatch')
            raw=validate_shard(torch.load(shard,map_location='cpu',weights_only=True),image_size)
            length=len(raw['observations']['rgb']);fitentry=li[eid];qentry=qi[eid]
            if fitentry['split']!=split or fitentry['source_shard_sha256']!=entry['sha256'] or qentry['source_shard_sha256']!=entry['sha256']:raise ValueError('Episode provenance mismatch')
            fitpath=relative(self.labels.parent,fitentry['shard'])
            if sha(fitpath)!=fitentry['sha256']:raise ValueError('Image target SHA mismatch')
            fit=torch.load(fitpath,map_location='cpu',weights_only=True)
            shapes={'com_projection_px':(length,2,2),'com_projection_visible':(length,2),'object_corners_px':(length,2,8,2),'object_corners_visible':(length,2,8),'fit_valid':(length,),'marker_projection_px':(length,2,2),'marker_reference_valid':(length,2)}
            if set(fit)!=FIT_FIELDS:raise ValueError('Only declared image-space target fields allowed; no fitted 3D/q regression')
            for key,shape in shapes.items():
                if fit[key].shape!=shape or not bool(torch.isfinite(fit[key]).all()):raise ValueError('Invalid weak target:'+key)
            for key in ('com_projection_visible','object_corners_visible','fit_valid','marker_reference_valid'):
                if bool(((fit[key]<0)|(fit[key]>1)).any()):raise ValueError('Invalid weak mask')
            allowed=torch.tensor(qentry['transition_allowed'],dtype=torch.bool)
            if allowed.shape!=(length-1,):raise ValueError('QA transition length mismatch')
            ev={k:torch.zeros(length-1,3,3) for k in EVENT_FIELDS}
            if events is not None:
                ee=event_index[eid]
                if ee['source_shard_sha256']!=entry['sha256'] or ee['split']!=split:raise ValueError('Event episode binding mismatch')
                ep=relative(self.event_path.parent,ee['shard'])
                if sha(ep)!=ee['sha256']:raise ValueError('Event SHA mismatch')
                ev=torch.load(ep,map_location='cpu',weights_only=True)
                if set(ev)!=EVENT_FIELDS:raise ValueError('Unexpected event fields')
                for k in EVENT_FIELDS:
                    if ev[k].shape!=(length-1,3,3) or not bool(torch.isfinite(ev[k]).all()) or bool(((ev[k]<0)|(ev[k]>1)).any()):raise ValueError('Invalid visible-event target/mask/confidence')
            feedback=raw['rewards']
            if reward_sidecar is not None and split=='train':
                if eid not in reward_index:raise ValueError('Training reward sidecar must cover every training episode')
                re=reward_index[eid]
                if re['split']!='train' or re['source_shard_sha256']!=entry['sha256']:raise ValueError('Scalar reward episode binding mismatch')
                rp=relative(self.reward_path.parent,re['shard'])
                if sha(rp)!=re['sha256']:raise ValueError('Scalar reward SHA mismatch')
                reward_only=torch.load(rp,map_location='cpu',weights_only=True)
                if set(reward_only)!={'rewards'}:raise ValueError('Reward sidecar accepts scalar rewards only, no truth components')
                feedback=reward_only['rewards']
                if feedback.shape!=(length-1,1) or not feedback.is_floating_point() or not bool(torch.isfinite(feedback).all()):raise ValueError('Finite T-1 scalar reward feedback required')
            self.episodes.append(dict(entry=entry,raw=raw,fit=fit,events=ev,qa=allowed,feedback_rewards=feedback))
        if any(e['split']!='train' or str(e['episode_id']) not in ids for e in reward_index.values()):raise ValueError('Reward-only training sidecar cannot export unbound/nontraining episodes')

    def windows(self,split,burn_in,horizon):
        if horizon not in (1,5,10) or burn_in<0:raise ValueError('Configure H1/5/10 with nonnegative history')
        return [(i,start) for i,e in enumerate(self.episodes) if e['entry']['split']==split
                for start in range(len(e['raw']['actions'])-burn_in-horizon+1)]

    def readiness(self):
        counts={}
        for split in sorted({e['entry']['split'] for e in self.episodes}):
            rows=[e for e in self.episodes if e['entry']['split']==split]
            mask=torch.cat([e['events']['event_mask'].bool() for e in rows])
            target=torch.cat([e['events']['event_target'] for e in rows])
            counts[split]=dict(raw_frames=sum(len(e['raw']['observations']['rgb']) for e in rows),
                RGB_fit_valid=sum(int(e['fit']['fit_valid'].sum()) for e in rows),
                event_positive=((target>=.5)&mask).sum(0).tolist(),event_negative=((target<.5)&mask).sum(0).tolist(),
                event_unknown=(~mask).sum(0).tolist())
        return dict(event_sidecar_supplied=self.event_manifest is not None,splits=counts,
            positive_contact_validation='requires positive resolved-interface support; negative/unknown-only slots do not establish contact recognition')

