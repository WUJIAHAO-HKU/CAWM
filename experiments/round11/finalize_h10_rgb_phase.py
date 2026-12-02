"""Freeze all fixed-cohort outcomes into the same H10 dataset for M0 and A2."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
BASE = Path('/opt/qawm-contact')
ROOT = BASE/'round11/matched-contact-campaign-v5-visual-reference'
PHASE = ROOT/'phase-H10'
COHORTS = [('release-rgb-data-v1',set(range(2026111901,2026111913))),
           ('contact-motion-rgb-data-v1',set(range(2026112001,2026112005)))]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.pending')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def copy(source, target):
    source,target = Path(source),Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError('Immutable phase file differs: '+str(target))
        return
    try:
        os.link(source,target)
    except OSError:
        shutil.copy2(source,target)


def module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value
    spec.loader.exec_module(value)
    return value


def terminal_cohorts():
    results=[]
    for name,seeds in COHORTS:
        path=BASE/'round11'/name/'STAGING_STATUS.json'
        if not path.exists():
            return None
        state=read(path)
        observed={int(row['episode_id']) for row in state['transferred']} | {int(row['seed']) for row in state['preserved_failures']}
        if state['pending'] or observed != seeds:
            return None
        results.append((name,state))
    return results


def finalize(outcomes):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if (PHASE/'READY.json').exists():
        return
    target=PHASE/'data'
    if target.exists():
        raise RuntimeError('An interrupted phase finalization must be inspected, never overwritten')
    for name in ['dataset','labels','events','rewards']:
        (target/name).mkdir(parents=True)
    old=ROOT/'data'
    dm,lm,rm,qm,em=[read(old/name/'manifest.json') if name!='quality' else
        read(old/'dataset/transition-quality-mask.json') for name in ['dataset','labels','rewards','quality','events']]
    de,le,re,qe,attachments=[],[],[],[],{}
    li={str(v['episode_id']):v for v in lm['episodes']}
    ri={str(v['episode_id']):v for v in rm['episodes']}
    qi={str(v['episode_id']):v for v in qm['episodes']}
    for entry in dm['episodes']:
        eid=str(entry['episode_id'])
        if entry['split']!='train':
            raise ValueError('Only registered training groups may enter H10')
        copy(old/'dataset'/entry['shard'],target/'dataset'/entry['shard'])
        fit=li[eid]
        for name in ['shard','measurement_cache','report','marker_reference_report']:
            copy(old/'labels'/fit[name],target/'labels'/fit[name])
        reward=ri[eid]
        copy(old/'rewards'/reward['shard'],target/'rewards'/reward['shard'])
        event_entry=next(v for v in em['episodes'] if str(v['episode_id'])==eid)
        events=torch.load(old/'events'/event_entry['shard'],map_location='cpu',weights_only=True)
        attachments[eid]={key:events[key].clone() for key in ['attachment_target','attachment_mask']}
        de.append(entry);le.append(fit);re.append(reward);qe.append(qi[eid])
    fitter_path=BASE/'round11/rgb_marker_reference.py'
    if sha(fitter_path)!=lm['marker_reference_fitter_sha256']:
        raise ValueError('Marker RGB algorithm changed')
    marker=module('h10_exact_marker_reference',fitter_path)
    census=[]
    for cohort,state in outcomes:
        incoming=BASE/'round11'/cohort
        for row in sorted(state['transferred'],key=lambda v:int(v['episode_id'])):
            eid=str(row['episode_id']);folder=incoming/eid
            source=read(folder/'dataset/manifest.json');fitm=read(folder/'targets/manifest.json')
            for key in ['full_native_condition_sha256','camera_condition_sha256']:
                if source[key]!=dm[key]:
                    raise ValueError('Physical or camera condition changed: '+eid)
            for key in ['fitter_sha256','cad_frustum_clip_sha256','robot_cad_sha256','robot_kinematics_sha256','known_edge_m']:
                if fitm[key]!=lm[key]:
                    raise ValueError('Object RGB target algorithm changed: '+eid)
            entry=source['episodes'][0]
            if str(entry['episode_id'])!=eid or entry['split']!='train' or any(str(e['episode_id'])==eid for e in de):
                raise ValueError('Unexpected, nontraining or duplicate episode')
            raw_path=folder/'dataset'/entry['shard']
            if sha(raw_path)!=entry['sha256']:
                raise ValueError('Incoming public shard changed')
            raw=torch.load(raw_path,map_location='cpu',weights_only=True)
            n=len(raw['observations']['rgb'])
            if n!=entry['frame_count'] or len(raw['actions'])!=n-1 or n<5:
                raise ValueError('Safe public prefix length differs')
            copy(raw_path,target/'dataset'/entry['shard'])
            fit=dict(fitm['episodes'][0]);fitpath=folder/'targets'/fit['shard']
            if sha(fitpath)!=fit['sha256']:
                raise ValueError('Incoming RGB labels changed')
            values=torch.load(fitpath,map_location='cpu',weights_only=True)
            if set(values)!={'com_projection_px','com_projection_visible','object_corners_px','object_corners_visible','fit_valid'}:
                raise ValueError('Unexpected incoming image-label fields')
            pixels=[];valid=[];reports=[]
            obs=raw['observations']
            for frame in range(n):
                rgb=obs['rgb'][frame].numpy()
                if rgb.shape[-1]!=3:
                    rgb=rgb.transpose(0,2,3,1)
                uv,mask,report=marker.reference(rgb,obs['intrinsic'][frame].double().numpy(),
                    obs['camera_to_world'][frame].double().numpy(),float(obs['support_plane_z_m'][frame].item()))
                pixels.append(uv);valid.append(mask);reports.append(report)
            values['marker_projection_px']=torch.tensor(np.asarray(pixels),dtype=torch.float32)
            values['marker_reference_valid']=torch.tensor(np.asarray(valid),dtype=torch.bool)
            dest=target/'labels'/fit['shard'];torch.save(values,dest);fit['sha256']=sha(dest)
            for name in ['measurement_cache','report']:
                copy(folder/'targets'/fit[name],target/'labels'/fit[name])
            fit['marker_reference_report']='episode-'+eid+'-marker-reference.json'
            save(target/'labels'/fit['marker_reference_report'],reports)
            fit['marker_reference_report_sha256']=sha(target/'labels'/fit['marker_reference_report'])
            reward_name='episode-'+eid+'-rewards.pt'
            copy(folder/'targets/scalar-rewards.pt',target/'rewards'/reward_name)
            reward=dict(episode_id=eid,split='train',source_shard_sha256=entry['sha256'],
                        shard=reward_name,sha256=sha(target/'rewards'/reward_name),
                        initial_state_source='actual_native_settling_endpoint',cohort=cohort)
            a=torch.load(folder/'targets/visual-attachment.pt',map_location='cpu',weights_only=True)
            bag={key:torch.zeros(n-1,3,3) for key in ['attachment_target','attachment_mask']}
            bag['attachment_target'][:,0,0]=a['attachment_target']
            bag['attachment_mask'][:,0,0]=a['attachment_mask'].float()*a['attachment_confidence']
            attachments[eid]=bag
            de.append(entry);le.append(fit);re.append(reward)
            qe.append(dict(episode_id=eid,source_shard_sha256=entry['sha256'],transition_allowed=[True]*(n-1)))
            census.append(dict(episode_id=eid,transitions=n-1,RGB_fit_frames=int(values['fit_valid'].sum()),
                weak_visual_attachment_windows=int((bag['attachment_mask']>0).sum()),
                source_collection_outcome=source.get('raw_collection_outcome'),nominal_success_not_inferred=True))
            save(PHASE/'STATUS.json',dict(phase='preparing_matched_RGB_labels',prepared_new_episodes=census,epoch=time.time()))
    merged=dict(dm,episodes=de,phase='H10',source_dataset_manifest_sha256=sha(old/'dataset/manifest.json'),
                additional_fixed_TRAIN_cohorts=[name for name,_ in outcomes],
                all_predeclared_outcomes_accounted=True,successful_action_demonstrations=False,
                formal_task_success=None)
    save(target/'dataset/manifest.json',merged);dsha=sha(target/'dataset/manifest.json')
    save(target/'dataset/transition-quality-mask.json',dict(qm,episodes=qe,source_dataset_manifest_sha256=dsha))
    save(target/'labels/manifest.json',dict(lm,episodes=le,source_dataset_manifest_sha256=dsha))
    sys.path[:0]=[str(ROOT/'source'),str(BASE/'source-v4-kernel5'),str(BASE/'round11/integrated-release-v7-margin2'),
                  str(BASE/'round7/online-rgb-support-cadclip-v5')]
    generator=module('h10_unchanged_RGB_event_generator',BASE/'round9/contact-rich-local-fit-v2/generate_weak_events.py')
    # The established writer creates its output itself.
    (target/'events').rmdir()
    generator.generate(target/'dataset/manifest.json',target/'labels/manifest.json',
        target/'dataset/transition-quality-mask.json',target/'events',BASE/'round7/online-rgb-support-cadclip-v5/declared-robot-colliders.json')
    events=read(target/'events/manifest.json')
    for entry in events['episodes']:
        p=target/'events'/entry['shard'];values=torch.load(p,map_location='cpu',weights_only=True)
        values.update(attachments[str(entry['episode_id'])]);torch.save(values,p);entry['sha256']=sha(p)
    events['visual_attachment_semantics']=em['visual_attachment_semantics']
    save(target/'events/manifest.json',events)
    save(target/'rewards/manifest.json',dict(rm,episodes=re,source_dataset_manifest_sha256=dsha,
        per_episode_initial_state_source_declared=True,initial_state_source='original lineage for old episodes; actual native settling for additional cohorts',
        camera_condition_sha256=dm['camera_condition_sha256']))
    campaign=PHASE/'campaign'
    shutil.copytree(ROOT/'campaign',campaign)
    contract=read(campaign/'training_protocol.json')
    contract['data']['training']=[str(e['episode_id']) for e in de]
    contract['data']['ready_bindings_path']=str(PHASE/'READY.json')
    contract['data']['source_cohorts']+=['contact-wide-aperture-train-v1','contact-motion-excitation-train-v1']
    contract['camera_condition_sha256']=dm['camera_condition_sha256']
    contract['architecture_factor']='Matched full M0 versus registered A2; same FP32 H10/K16/I1 MPPI budget; QAT/allocation separate subsequent factors'
    amendment_name='matched-expanded-H10-amendment-v10.json'
    contract['immutable_campaign_files'].append(amendment_name)
    save(campaign/amendment_name,dict(schema='matched-expanded-RGB-H10-v1',predecessor_campaign_sha256=sha(ROOT/'campaign/contract-manifest.json'),
        cohorts=[state for _,state in outcomes],census=census,counts_preserved=dict(grounding=5000,H1=100,H5=100),
        target_H10_updates=100,effective_batch=4,stable_RGB_likelihood_backend='canonical-runtime-v18-stable-RGB-contact-likelihood',
        neural_library_manifest_sha256=sha(ROOT/'source/source-manifest.json'),
        no_simulator_contact_or_pose_training_targets=True,no_DEV_or_test_reuse=True))
    save(campaign/'training_protocol.json',contract)
    save(campaign/'contract-manifest.json',dict(schema='qawm-expanded-H10-campaign-v1',files={p.name:sha(p) for p in sorted(campaign.glob('*.json')) if p.name!='contract-manifest.json'}))
    from joint_data import PublicJointEpisodes
    bindings={name:dict(path=str(p),sha256=sha(p)) for name,p in [
        ('dataset',target/'dataset/manifest.json'),('labels',target/'labels/manifest.json'),
        ('quality',target/'dataset/transition-quality-mask.json'),('events',target/'events/manifest.json'),
        ('rewards',target/'rewards/manifest.json')]}
    data=PublicJointEpisodes(bindings['dataset']['path'],bindings['dataset']['sha256'],bindings['labels']['path'],bindings['labels']['sha256'],
        bindings['quality']['path'],bindings['quality']['sha256'],events=bindings['events']['path'],event_sha=bindings['events']['sha256'],
        reward_sidecar=bindings['rewards']['path'],reward_sha=bindings['rewards']['sha256'])
    entry=PHASE/'entry/train_full_joint.py';binder=PHASE/'bind_h10_phase_parent.py'
    files={p.name:sha(p) for p in sorted(entry.parent.glob('*.py'))}
    expected=dict(full_source_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
        full_source_files=files,dataset_manifest_sha256=bindings['dataset']['sha256'],
        weak_image_label_manifest_sha256=bindings['labels']['sha256'],quality_sha256=bindings['quality']['sha256'],
        event_manifest_sha256=bindings['events']['sha256'],reward_sidecar_manifest_sha256=bindings['rewards']['sha256'],
        campaign_manifest_hashes={name:sha(campaign/name) for name in contract['immutable_campaign_files'] if (campaign/name).is_file()})
    save(PHASE/'READY.json',dict(schema='matched-H10-expanded-RGB-phase-v1',
        training_entry=dict(path=str(entry),sha256=sha(entry)),parent_binder=dict(path=str(binder),sha256=sha(binder)),
        bindings=bindings,campaign=str(campaign),expected_new_protocol=expected,
        readiness=data.readiness(),structural_H10_windows=len(data.windows('train',3,10)),
        actual_full_physical_H10_admission='Checked on all10 predicted physical steps before each counted optimizer update',
        common_new_dataset_for_M0_A2=True,census=census,epoch=time.time()))
    save(PHASE/'STATUS.json',dict(phase='ready',epoch=time.time()))


def main():
    import fcntl
    PHASE.mkdir(exist_ok=True)
    with (PHASE/'finalizer.lock').open('a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.time()+24*3600
        while time.time()<deadline:
            outcomes=terminal_cohorts()
            if outcomes is not None:
                finalize(outcomes)
                return
            save(PHASE/'STATUS.json',dict(phase='waiting_all_fixed_TRAIN_outcomes',epoch=time.time()))
            time.sleep(20)
        raise TimeoutError('Bounded H10 data finalization wait expired')


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        save(PHASE/'STATUS.json',dict(phase='failed',error=repr(error),traceback=traceback.format_exc(),epoch=time.time()))
        raise
