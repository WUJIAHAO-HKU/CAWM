"""Resumable, bounded full neural-model training; no Isaac dependency.

Formal budgets are read from the root-owned campaign contract. Development
smokes are separately named and cannot promote a formal checkpoint. A real
optimizer step is counted only after its full effective batch has accumulated.
"""
from pathlib import Path
import argparse,dataclasses,hashlib,json,os,random,sys,time,traceback


def main():
    p=argparse.ArgumentParser()
    for name in ('model-source','runtime','runtime-sha','dataset','dataset-sha','labels','labels-sha','quality','quality-sha','output'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--events');p.add_argument('--events-sha');p.add_argument('--campaign')
    p.add_argument('--model-source-sha')
    p.add_argument('--reward-sidecar');p.add_argument('--reward-sha')
    p.add_argument('--variant',choices=('M0','A1','A2','A3'),default='M0')
    p.add_argument('--variant-source');p.add_argument('--variant-sha')
    p.add_argument('--resume-amendment');p.add_argument('--resume');p.add_argument('--seed',type=int,choices=(0,1,2),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--phase',choices=('grounding','joint'),required=True)
    p.add_argument('--horizon',type=int,choices=(1,5,10),default=1);p.add_argument('--burn-in',type=int,default=3)
    p.add_argument('--max-seconds',type=float,default=7200)
    p.add_argument('--development-only',action='store_true');p.add_argument('--development-updates',type=int,default=1)
    p.add_argument('--development-batch',type=int,default=1)
    p.add_argument('--microbatch',type=int,default=0,help='0 uses the entire effective batch in one batched physics rollout')
    p.add_argument('--initialize-from');p.add_argument('--initialize-from-sha')
    a=p.parse_args();started=time.monotonic();out=Path(a.output).resolve();lease=None
    if a.initialize_from and (a.resume or not a.development_only or (out/'checkpoint.pt').exists()):raise ValueError('Weights-only initial transfer requires a new explicitly nonfinal stage; existing runs use resume')
    out.mkdir(parents=True,exist_ok=bool(a.resume) or bool(a.initialize_from))
    status=dict(phase='setup',pid=os.getpid(),actual_optimizer_updates_this_block=0,actual_motion_updates_this_block=0,
        formal=not a.development_only,complete=False)
    def save_status():
        status['elapsed_s']=time.monotonic()-started
        temp=out/'status.json.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(out/'status.json')
    save_status()
    try:
        if a.device=='cuda':
            import fcntl,subprocess
            lease=Path(f'/opt/qawm-contact/leases/gpu{a.gpu}.lock').open('a+')
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            uuid=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
            if any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):raise RuntimeError('Owned GPU not idle before training')
            os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu);status['GPU_preflight']=apps
        os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
        import torch
        torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed)
        if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.8,0)
        sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(a.model_source).resolve()),str(Path(a.runtime).resolve())]
        from full_model import FullVisualQAWMContact,ARCHITECTURE
        from joint_data import PublicJointEpisodes,sha
        from joint_objective import grounding_objective,full_joint_objective,batch_windows,screen_neural_window,screen_physical_window,DEFAULT_WEIGHTS
        from training_recipe import load_bound_recipe,phase_hyperparameters,apply_phase_hyperparameters,geometry_weight
        from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
        from integrated_entry import prepare_integrated_model
        if sha(Path(a.runtime)/'source-manifest.json')!=a.runtime_sha:raise ValueError('Explicit runtime SHA mismatch')
        source_path=Path(__file__).resolve().parent
        source_hashes={f.name:sha(f) for f in source_path.glob('*.py')}
        source_digest=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
        native_manifest_sha=sha(Path(a.model_source)/'source-manifest.json')
        if a.model_source_sha is not None and native_manifest_sha!=a.model_source_sha:raise ValueError('Native model definition source SHA mismatch')
        if not a.development_only and a.model_source_sha is None:raise ValueError('Formal training requires explicit native model definition source SHA')
        variant_builder=None
        if a.variant_source:
            import importlib.util
            if not a.variant_sha or sha(a.variant_source)!=a.variant_sha:raise ValueError('Variant helper SHA mismatch')
            spec=importlib.util.spec_from_file_location('qawm_formal_variants',a.variant_source)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            variant_builder=module.build_variant
        elif a.variant!='M0':raise ValueError('A named ablation requires the bound root variant implementation')
        make_model=lambda cfg:FullVisualQAWMContact(cfg) if variant_builder is None else variant_builder(cfg,a.variant)
        data=PublicJointEpisodes(a.dataset,a.dataset_sha,a.labels,a.labels_sha,a.quality,a.quality_sha,
            events=a.events,event_sha=a.events_sha,reward_sidecar=a.reward_sidecar,reward_sha=a.reward_sha)
        readiness=data.readiness();(out/'data-readiness.json').write_text(json.dumps(readiness,indent=2))
        campaign={};campaign_hashes={}
        if not a.development_only:
            if not a.campaign:raise ValueError('Formal training requires the root-owned campaign directory')
            cp=Path(a.campaign)
            campaign=json.loads((cp/'training_protocol.json').read_text())
            immutable_files=campaign.get('immutable_campaign_files',[
                'training_protocol.json','architecture_contract.json','world_model_matrix.json','protocol-amendment-v2.json'])
            campaign_hashes={name:sha(cp/name) for name in immutable_files if (cp/name).is_file()}
            if 'execution_state.json' in campaign_hashes:raise ValueError('Mutable execution state cannot be resume lineage')
            if not (cp/'protocol-amendment-v2.json').is_file():raise ValueError('Formal full-horizon/Lgeom training requires campaign-v2 amendment')
            if campaign.get('reward_contract'):
                reward_contract_path=cp/campaign['reward_contract']
                reward_contract=json.loads(reward_contract_path.read_text())
                if a.phase=='joint' and reward_contract.get('required_for_formal_joint',False):
                    if data.reward_manifest is None:raise ValueError('Formal joint data not ready: trusted lift/release scalar reward-only sidecar required')
                    if data.reward_manifest.get('reward_contract_sha256')!=sha(reward_contract_path):raise ValueError('Reward sidecar differs from frozen campaign reward contract')
                    if data.reward_manifest.get('environment_feedback_source_sha256')!=reward_contract['source_sha256']:raise ValueError('Reward sidecar generator differs from trusted environment scalar implementation')
            if not campaign['from_scratch_native_initialization']:raise ValueError('Unexpected formal initialization contract')
            ids={str(e['entry']['episode_id']) for e in data.episodes if e['entry']['split']=='train'}
            if ids!=set(campaign['data']['training']):raise ValueError('Formal training must use exactly preregistered train episodes; inspected501-504 are development only')
            if a.max_seconds>campaign['float_joint']['per_job_wall_bound_s']:raise ValueError('Owned block exceeds preregistered bound')
            batch=campaign['observation_grounding']['effective_batch'] if a.phase=='grounding' else campaign['float_joint']['effective_batch']
            target=campaign['observation_grounding']['optimizer_updates'] if a.phase=='grounding' else next(r['motion_bearing_optimizer_updates'] for r in campaign['float_joint']['schedule'] if r['H']==a.horizon)
        else:
            batch=a.development_batch;target=a.development_updates
        if batch<1 or target<1:raise ValueError('Positive effective batch/update budget required')
        microbatch=a.microbatch or batch
        if microbatch<1 or microbatch>batch or batch%microbatch:raise ValueError('Microbatch must divide the unchanged effective batch')
        if a.phase=='joint' and not readiness['event_sidecar_supplied']:
            raise ValueError('Full joint data not ready: explicit nine-event masked sidecar required; unknown labels must not be invented')
        recipe,recipe_sha=load_bound_recipe(campaign,Path(a.campaign) if a.campaign else Path('.'),formal=not a.development_only)
        phase_key='grounding' if a.phase=='grounding' else f'H{a.horizon}'
        phase_hp=phase_hyperparameters(recipe,phase_key)
        device='cuda:0' if a.device=='cuda' else 'cpu'
        payload=None;initialization_record=None
        if a.resume:
            payload=torch.load(a.resume,map_location='cpu',weights_only=True)
            if payload['architecture']!=ARCHITECTURE:raise ValueError('Explicit full-model migration required; cannot restore old world20 as formal init')
            model=make_model(NativeCubeModelConfig(**payload['config']))
            model.load_state_dict(payload['state_dict'],strict=True)
            initialization_record=payload['training_protocol'].get('initial_weights_only_transfer')
        elif a.initialize_from:
            if not a.initialize_from_sha or sha(a.initialize_from)!=a.initialize_from_sha:raise ValueError('Initial full-model checkpoint SHA mismatch')
            warm=torch.load(a.initialize_from,map_location='cpu',weights_only=True)
            if warm['architecture']!=ARCHITECTURE or warm['training_protocol']['variant_id']!=a.variant:raise ValueError('Full architecture/variant differs from initializer')
            model=make_model(NativeCubeModelConfig(**warm['config']));model.load_state_dict(warm['state_dict'],strict=True)
            initialization_record=dict(path=a.initialize_from,sha256=a.initialize_from_sha,prior_actual_phase_updates=warm['resume']['phase_updates'],
                same_architecture_strict_load=True,optimizer_transferred=False,new_phase_update_counts_start_at_zero=True)
            del warm
        else:model=make_model(NativeCubeModelConfig(keypoint_kernel_size=5))
        model=model.to(device)
        prepare_integrated_model(model,backend='tensor',compile_geometry=False,strict=False,observer_source=None)
        if model.integrated_physics_provenance['release_manifest_sha256']!=a.runtime_sha:raise RuntimeError('Imported runtime differs from explicitly bound runtime')
        if not hasattr(model.physics,'_load_aware_callback_calls') and 'hook' not in json.dumps(json.loads((Path(a.runtime)/'source-manifest.json').read_text())):
            # Attribute is initialized on step, so source verification is the
            # authoritative readiness check before the first world rollout.
            hook_text=(Path(a.runtime)/'load_aware_step.py').read_text()
            if 'callable(control)' not in hook_text:raise ValueError('Formal load-conditioned residual callback absent from runtime')
        for param in model.parameters():param.requires_grad_(True)
        visual_prefixes=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')
        vision=[v for n,v in model.named_parameters() if n.startswith(visual_prefixes)]
        other=[v for n,v in model.named_parameters() if not n.startswith(visual_prefixes)]
        optimizer=torch.optim.AdamW([
            dict(params=vision,lr=phase_hp['vision_learning_rate'],qawm_role='vision'),
            dict(params=other,lr=phase_hp['other_learning_rate'],qawm_role='other')],weight_decay=phase_hp['weight_decay'])
        if a.phase=='grounding':
            samples=[(i,f) for i,e in enumerate(data.episodes) if e['entry']['split']=='train' for f in range(len(e['raw']['observations']['rgb']))]
        else:samples=data.windows('train',a.burn_in,a.horizon)
        if not samples:raise ValueError('No complete preregistered windows; H/batch cannot be silently shortened')
        counts=dict(grounding=0,H1=0,H5=0,H10=0);attempts=0;pending=0;pending_rows=[];order=[];cursor=0;epoch=0
        rng=random.Random(a.seed)
        structural_inactive={}
        if a.variant=='A1':
            structural_inactive=dict(posterior_weight_hh=model.posterior.weight_hh.numel(),
                imagination_weight_hh=model.imagination.weight_hh.numel(),
                imagination_hidden_input_columns=model.imagination.weight_ih[:,:128].numel())
        active_parameters=sum(p.numel() for p in model.parameters())-sum(structural_inactive.values())
        protocol=dict(schema='qawm-full-neural-joint-training-v5',architecture=ARCHITECTURE,variant_id=a.variant,
            architecture_config=model.architecture_config,
            variant_source=a.variant_source,variant_helper_sha256=a.variant_sha,
            initialization='fresh native random initialization per seed; no Task1/legacy world weights',seed=a.seed,
            formal=not a.development_only,phase=a.phase,H=a.horizon,burn_in=a.burn_in,effective_batch=batch,target_phase_updates=target,
            physical_microbatch=microbatch,grounding_observed_history_frames=0,
            horizon_completion='all computed physical steps and QA transitions must pass full H; no truncated-prefix update counted as H5/H10',
            cheap_screening='current/past neural geometry+consecutive velocity only, every raw draw logged; accepted windows recomputed as true batchedB4',
            geometry_auxiliary='raw neural COM/q CAD nonpenetration, original2um normalization; grounding curriculum0x500 then linear to1; joint1; no fitted pose replacement',
            training_recipe_sha256=recipe_sha,training_recipe=recipe,
            optimizer='AdamW',learning_rate=phase_hp['other_learning_rate'],vision_learning_rate=phase_hp['vision_learning_rate'],
            weight_decay=phase_hp['weight_decay'],loss_weights=DEFAULT_WEIGHTS,
            loss_weights_geometry_schedule='per actual completed grounding optimizer count; recorded for every attempt; all joint weights1',
            model_source=str(Path(a.model_source)),full_source_sha256=source_digest,full_source_files=source_hashes,
            model_source_manifest_sha256=native_manifest_sha,
            runtime=str(Path(a.runtime)),runtime_manifest_sha256=a.runtime_sha,
            dataset_manifest_sha256=a.dataset_sha,weak_image_label_manifest_sha256=a.labels_sha,quality_sha256=a.quality_sha,
            event_manifest_sha256=a.events_sha,campaign_manifest_hashes=campaign_hashes,
            reward_sidecar_manifest_sha256=a.reward_sha,
            reward_feedback='original environment scalar' if a.reward_sidecar is None else 'bound training-only scalar sidecar; no truth components or reward inputs to model',
            observation='current/past PublicObservation -> trainable dual RGB COM/6D orientation; no fitted pose input',
            weak_targets='current-frame offline RGB/CAD fit COM projections/corners and masked visible events; no simulator pose/contact',
            orientation='shared24-cube-symmetry image corner loss, no fitted quaternion regression',
            residual='NN(belief,action,actual model-predicted baseline load), FP32 SI output; runtime dt/control once',
            future_boundary='image-free imagined rollout completed before no-grad future posterior targets',
            uncertainty='proper Gaussian weak-COM image NLL,1px measurement floor; calibration concerns RGB weak references',
            motion_counter='optimizer containing effective_batch accepted motion-supervised windows; auxiliary-only steps separate',
            logical_parameters=sum(p.numel() for p in model.parameters()),resident_parameters=sum(p.numel() for p in model.parameters()),
            active_parameters=active_parameters,structurally_inactive_resident_elements=structural_inactive,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            all_active_learned_modules_trainable=True,raw_sample_count=len(samples),qualification_promoted=False)
        if initialization_record:
            protocol.update(initialization='Explicit strict full-model weights-only transfer from short-trajectory pretraining; joint training on frozen complete-task snapshot',
                initial_weights_only_transfer=initialization_record,
                current_stage='Full architecture stage1 joint fine-tuning on10 complete600Hz training trajectories',
                final_paper_generalization_or_SR_claim=False)
        if payload:
            previous=payload['training_protocol']
            same_phase=payload['resume']['phase_key']==phase_key
            stable_keys=('architecture','variant_id','variant_helper_sha256','seed','formal','model_source','model_source_manifest_sha256','full_source_sha256','runtime_manifest_sha256','dataset_manifest_sha256','weak_image_label_manifest_sha256','quality_sha256','campaign_manifest_hashes','training_recipe_sha256')
            if same_phase:stable_keys+=('event_manifest_sha256','reward_sidecar_manifest_sha256','effective_batch','physical_microbatch')
            if a.resume_amendment:
                sys.path.insert(0,str(Path(__file__).resolve().parent))
                from h10_resume_amendment import validate
                protocol['resume_amendment']=validate(a.resume_amendment,payload,a.resume,protocol,stable_keys,phase_key)
            else:
                for k in stable_keys:
                    if previous[k]!=protocol[k]:raise ValueError('Resume binding changed:'+k)
                if 'resume_amendment' in previous:protocol['resume_amendment']=previous['resume_amendment']
            resume=payload['resume'];counts=resume['phase_updates'];optimizer.load_state_dict(resume['optimizer'])
            rng.setstate(resume['sampler_rng']);torch.set_rng_state(resume['torch_rng'])
            if a.device=='cuda' and resume['cuda_rng'] is not None:torch.cuda.set_rng_state_all(resume['cuda_rng'])
            if resume['phase_key']==phase_key:
                attempts=resume['attempts'];pending=resume['pending'];pending_rows=resume['pending_rows'];order=resume['order'];cursor=resume['cursor'];epoch=resume['epoch']
                for n,param in model.named_parameters():
                    grad=resume['pending_gradients'].get(n)
                    if grad is not None:param.grad=grad.to(param)
            elif resume['pending']:raise ValueError('Cannot change phase with uncommitted accumulated gradients')
        # Optimizer restoration also restores old param-group LRs. Apply the
        # current explicit phase AFTER restoration, retaining all Adam moments.
        protocol['phase_optimizer_application']=apply_phase_hyperparameters(
            optimizer,recipe,phase_key,optimizer_was_restored=payload is not None)
        if not a.development_only and a.phase=='joint':
            if counts['grounding']<campaign['observation_grounding']['optimizer_updates']:raise ValueError('Complete matched visual grounding before formal joint training')
            for prior in (1,5,10):
                if prior<a.horizon and counts[f'H{prior}']<next(r['motion_bearing_optimizer_updates'] for r in campaign['float_joint']['schedule'] if r['H']==prior):raise ValueError('Complete preceding formal horizon before advancing')
        (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
        initial_this_phase=counts[phase_key];actual_block=0
        def checkpoint():
            state=dict(config=dataclasses.asdict(model.cfg),architecture=ARCHITECTURE,architecture_config=model.architecture_config,
                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},training_protocol=protocol,
                physical_provenance=model.integrated_physics_provenance,
                resume=dict(phase_updates=counts,phase_key=phase_key,optimizer=optimizer.state_dict(),sampler_rng=rng.getstate(),
                    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else None,
                    order=order,cursor=cursor,epoch=epoch,attempts=attempts,pending=pending,pending_rows=pending_rows,
                    pending_gradients={n:p.grad.detach().cpu() for n,p in model.named_parameters() if p.grad is not None}))
            temporary=out/'checkpoint.pt.tmp';torch.save(state,temporary);temporary.replace(out/'checkpoint.pt')
        checkpoint();rejected=0;empty_epochs=0;screen_cache={};raw_draws=0
        with (out/'training.jsonl').open('a') as log:
            while counts[phase_key]<target and time.monotonic()-started<a.max_seconds:
                if cursor>=len(order):
                    if order and empty_epochs>=2 and pending==0:break
                    order=list(range(len(samples)));rng.shuffle(order);cursor=0;epoch+=1;empty_epochs+=1
                indices=[]
                while len(indices)<microbatch and time.monotonic()-started<a.max_seconds:
                    if cursor>=len(order):order=list(range(len(samples)));rng.shuffle(order);cursor=0;epoch+=1;empty_epochs+=1
                    candidate=order[cursor];cursor+=1;raw_draws+=1
                    if a.phase=='joint':
                        cache_key=(int(model.optimizer_steps),candidate)
                        if cache_key not in screen_cache:
                            eidx,window_start=samples[candidate]
                            episode=data.episodes[eidx];frame=window_start+a.burn_in
                            eligible,screen=screen_neural_window(model,episode,window_start,a.burn_in,device)
                            qa_ok=bool(episode['qa'][frame:frame+a.horizon].all())
                            future_fit=episode['fit']['fit_valid'][frame+1:frame+a.horizon+1].bool()
                            future_views=episode['fit']['com_projection_visible'][frame+1:frame+a.horizon+1].bool().any(-1)
                            target_ok=bool((future_fit&future_views).any())
                            # Full physical rollout is evaluated exactly once by
                            # full_joint_objective after neural screening. Re-running
                            # image-free physics here duplicated the expensive rollout
                            # and consumed the phase budget without changing the model.
                            screen.update(full_horizon_QA_pass=qa_ok,
                                any_future_weak_COM_target=target_ok,
                                full_physical_horizon_pass=None,
                                physical_step_validity=[],
                                physical_rejected='deferred_to_full_joint_objective',
                                target_mask_is_training_curation_not_model_input=True)
                            screen_cache[cache_key]=(eligible and qa_ok and target_ok,screen)
                        eligible,screen=screen_cache[cache_key]
                        log.write(json.dumps(dict(type='causal_neural_screen',raw_draw=raw_draws,sample_index=candidate,
                            optimizer_step=int(model.optimizer_steps),eligible=eligible,screen=screen,
                            duplicate_in_current_batch=candidate in indices))+'\n');log.flush()
                        if not eligible:
                            rejected+=1
                            if len(screen_cache)>=len(samples) and sum(int(v[0]) for v in screen_cache.values())<microbatch:break
                            continue
                        if candidate in indices:
                            if len(screen_cache)>=len(samples) and sum(int(v[0]) for v in screen_cache.values())<microbatch:break
                            continue
                    indices.append(candidate)
                if len(indices)!=microbatch:
                    status['incomplete_screened_batch_indices']=indices
                    break
                selected=[(data.episodes[samples[index][0]],samples[index][1]) for index in indices]
                attempts+=1
                info=dict(attempt=attempts,epoch=epoch,episode_id=[e['entry']['episode_id'] for e,_ in selected],sample_indices=indices,
                    frame_or_start=[v for _,v in selected],physical_microbatch=microbatch,
                    phase_key=phase_key,phase_updates=counts[phase_key],effective_batch_pending=pending,
                    geometry_weight=geometry_weight(recipe,phase_key,counts[phase_key]),
                    phase_learning_rates=[dict(role=g['qawm_role'],lr=g['lr']) for g in optimizer.param_groups])
                status.update(phase='forward',current=info,actual_optimizer_updates_this_block=actual_block);save_status()
                model.train()
                weights=DEFAULT_WEIGHTS.copy();weights['raw_neural_CAD_nonpenetration']=info['geometry_weight']
                if a.phase=='grounding':
                    episode=batch_windows(selected,0,0)
                    loss,stats=grounding_objective(model,episode,0,0,device,weights);motion=None
                else:
                    episode=batch_windows(selected,a.burn_in,a.horizon)
                    loss,motion,stats=full_joint_objective(model,episode,0,a.burn_in,a.horizon,device,weights)
                info['stats']=stats
                if loss is None:
                    rejected+=1;info['rejected']=stats['rejected'];log.write(json.dumps(info)+'\n');log.flush();save_status();continue
                if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite joint loss; no optimizer step committed')
                status['phase']='backward';save_status();(loss*(microbatch/batch)).backward();pending+=microbatch;pending_rows.append(info)
                if pending<batch:
                    log.write(json.dumps(dict(**info,accumulated_not_optimizer_update=True))+'\n');log.flush();continue
                named=list(model.named_parameters());evidence={};before={n:p.detach().clone() for n,p in named}
                for n,param in named:
                    if param.grad is not None and not bool(torch.isfinite(param.grad).all()):raise RuntimeError('Nonfinite gradient:'+n)
                    group=n.split('.')[0];g=evidence.setdefault(group,dict(tensors=0,nonzero_gradient_tensors=0,changed_tensors=0,gradient_abs_max=0.))
                    g['tensors']+=1
                    if param.grad is not None:
                        mx=float(param.grad.detach().abs().max());g['gradient_abs_max']=max(g['gradient_abs_max'],mx);g['nonzero_gradient_tensors']+=int(mx>0)
                if not any(e['nonzero_gradient_tensors'] for e in evidence.values()):raise RuntimeError('Zero-gradient batch cannot count as training')
                torch.nn.utils.clip_grad_norm_(model.parameters(),recipe['gradient_clip_norm'])
                optimizer.step()
                for n,param in named:evidence[n.split('.')[0]]['changed_tensors']+=int(not torch.equal(before[n],param.detach()))
                optimizer.zero_grad(set_to_none=True);pending=0;pending_rows=[];counts[phase_key]+=1;actual_block+=1;empty_epochs=0;screen_cache.clear()
                model.optimizer_steps.add_(1)
                if a.phase=='grounding':model.perception_optimizer_steps.add_(1)
                else:model.world_optimizer_steps.add_(1)
                update=dict(**info,optimizer_committed=True,phase_updates_after=counts[phase_key],evidence=evidence,
                    total_optimizer_steps=int(model.optimizer_steps),world_optimizer_steps=int(model.world_optimizer_steps),
                    perception_optimizer_steps=int(model.perception_optimizer_steps),elapsed_s=time.monotonic()-started,
                    motion_gradient_attribution='joint loss route; no claim of isolated motion-only per-module gradients')
                log.write(json.dumps(update)+'\n');log.flush();checkpoint()
                status.update(phase='optimizer_completed',phase_updates=counts,actual_optimizer_updates_this_block=actual_block,
                    actual_motion_updates_this_block=actual_block if a.phase=='joint' else 0,rejected_samples=rejected,last_gradient_evidence=evidence);save_status()
        checkpoint()
        status.update(phase='complete' if counts[phase_key]>=target else 'bounded_incomplete',complete=counts[phase_key]>=target,
            phase_updates=counts,pending_effective_batch_samples=pending,rejected_samples=rejected,checkpoint_sha256=sha(out/'checkpoint.pt'),
            initial_this_phase=initial_this_phase,stop_reason='budget_complete' if counts[phase_key]>=target else 'owned_time_bound_or_neural_readiness',
            raw_sampler_draws_this_block=raw_draws,
            control_qualified=False,orientation_qualified=bool(model.orientation_qualified));save_status()
    except BaseException as error:
        status.update(phase='failed',error=repr(error),traceback=traceback.format_exc());save_status();raise
    finally:
        if lease is not None:
            import fcntl
            fcntl.flock(lease,fcntl.LOCK_UN);lease.close()


if __name__=='__main__':main()


