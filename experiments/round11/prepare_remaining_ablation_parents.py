"""Qualify shared one-frame grounding for the explicit A1/A3 ablations.

This creates initialization artifacts, never training-result artifacts. Inherited
grounding updates and each variant's new optimizer updates remain distinct.
"""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

B=Path('/opt/qawm-contact/round11')
T=B/'matched-contact-campaign-v5-visual-reference'
D=B/'remaining-ablations-shared-pretraining-v1'
SOURCE=T/'source'
RUNTIME=B/'integrated-release-v7-margin2'
VARIANT=Path('/opt/qawm-contact/round6/formal-main-campaign-v1/ablation_variants.py')
VISUAL=('vision.','visibility_head.','orientation_head.','node_roi_project.','edge_roi_project.')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(2)
    D.mkdir(exist_ok=False)
    status=dict(phase='CPU_shared_grounding_equivalence',pid=os.getpid(),GPU_jobs_started=0,
        actual_new_optimizer_updates=0,formal_result=False,epoch=time.time())
    def save(**values):
        status.update(values,epoch=time.time());(D/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        sys.path[:0]=[str(SOURCE),str(RUNTIME),'/opt/qawm-contact/source-v4-kernel5']
        from full_model import restore_full_model
        from joint_data import PublicJointEpisodes
        from joint_objective import batch_windows,grounding_objective,DEFAULT_WEIGHTS
        spec=importlib.util.spec_from_file_location('shared_pretraining_verified_variants',VARIANT)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        ready=read(T/'READY.json')
        if sha(SOURCE/'source-manifest.json')!=ready['source_manifest_sha256']:raise RuntimeError('Current neural source changed')
        for name,digest in read(SOURCE/'source-manifest.json')['files'].items():
            if sha(SOURCE/name)!=digest:raise RuntimeError('Current neural source member changed:'+name)
        parent=T/'runs/M0/seed0/grounding/checkpoint.pt';parent_sha=sha(parent)
        payload=torch.load(parent,map_location='cpu',weights_only=True)
        if payload['resume']['phase_updates']!=dict(grounding=5000,H1=0,H5=0,H10=0) or payload['resume']['pending']:
            raise RuntimeError('Use completed grounding with no world update or partial batch')
        if int(payload['state_dict']['world_optimizer_steps'])!=0:raise RuntimeError('Dynamics pretraining is not shared')
        protocol=payload['training_protocol']
        if protocol['grounding_observed_history_frames']!=0:raise RuntimeError('Observed-history training cannot be shared with A1')
        historical=[]
        for root in [B/'matched-contact-campaign-v3/source',B/'matched-contact-campaign-v4-margin2/source',SOURCE]:
            text=(root/'train_full_joint.py').read_text()
            if 'episode=batch_windows(selected,0,0)' not in text or 'grounding_objective(model,episode,0,0,device,weights)' not in text:
                raise RuntimeError('Grounding history differs in retained training lineage')
            historical.append(dict(path=str(root/'train_full_joint.py'),sha256=sha(root/'train_full_joint.py'),single_observed_frame=True))
        bindings=ready['bindings']
        for value in bindings.values():
            if sha(value['path'])!=value['sha256']:raise RuntimeError('The matched grounding pool changed')
        a=bindings
        data=PublicJointEpisodes(a['dataset']['path'],a['dataset']['sha256'],a['labels']['path'],a['labels']['sha256'],
            a['quality']['path'],a['quality']['sha256'],events=a['events']['path'],event_sha=a['events']['sha256'],
            reward_sidecar=a['rewards']['path'],reward_sha=a['rewards']['sha256'])
        by_id={e['entry']['episode_id']:e for e in data.episodes}
        selected=[(by_id[key],offset) for key,offset in [('2026111401',1),('2026111402',2),('2026111403',3),('2026111404',4)]]
        episode=batch_windows(selected,0,0)
        reference=restore_full_model(payload,runtime_path=str(RUNTIME),runtime_sha256=protocol['runtime_manifest_sha256'],device='cpu',backend='tensor')
        original_names=list(dict(reference.named_parameters()))
        original_groups=[[n for n in original_names if n.startswith(VISUAL)],
                         [n for n in original_names if not n.startswith(VISUAL)]]
        old_opt=payload['resume']['optimizer'];old_ids={}
        for names,group in zip(original_groups,old_opt['param_groups']):
            if len(names)!=len(group['params']):raise RuntimeError('Original optimizer/name mapping differs')
            old_ids.update(zip(names,group['params']))
        removed_names=[n for n in original_names if n.startswith(('residual_head.','residual_load_adapter.'))]
        if any(old_ids[n] in old_opt['state'] for n in removed_names):
            raise RuntimeError('Residual parameters received grounding optimizer state; A3 cannot share this grounding')
        reference.train();reference.zero_grad(set_to_none=True)
        loss,_=grounding_objective(reference,episode,0,0,'cpu',DEFAULT_WEIGHTS)
        if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite shared-grounding reference')
        loss.backward()
        grad={name:None if p.grad is None else p.grad.detach().clone() for name,p in reference.named_parameters()}
        ref_loss=loss.detach().clone();del loss
        reports=[];parents={}
        for role in ['A1','A3']:
            incoming=copy.deepcopy(payload)
            incoming['training_protocol']=dict(protocol,variant_id=role,variant_source=str(VARIANT),variant_helper_sha256=sha(VARIANT))
            if role=='A3':incoming['state_dict']={k:v for k,v in incoming['state_dict'].items() if not k.startswith(('residual_head.','residual_load_adapter.'))}
            model=restore_full_model(incoming,runtime_path=str(RUNTIME),runtime_sha256=protocol['runtime_manifest_sha256'],
                device='cpu',backend='tensor',variant_builder=module.build_variant)
            common=[name for name,_ in model.named_parameters()]
            initial_equal=all(torch.equal(model.state_dict()[n],payload['state_dict'][n]) for n in model.state_dict())
            if not initial_equal:raise RuntimeError('A shared pretrained tensor changed')
            model.train();model.zero_grad(set_to_none=True)
            current,_=grounding_objective(model,episode,0,0,'cpu',DEFAULT_WEIGHTS)
            current.backward()
            gradient_equal=True;compared=0
            for name,p in model.named_parameters():
                wanted=grad[name]
                equal=(p.grad is None and wanted is None) or (p.grad is not None and wanted is not None and torch.equal(p.grad,wanted))
                gradient_equal=gradient_equal and equal;compared+=1
            equal_loss=torch.equal(ref_loss,current.detach())
            if not equal_loss or not gradient_equal:raise RuntimeError('Single-frame grounding loss/gradient differs for '+role)
            new_names=[[n for n in common if n.startswith(VISUAL)],[n for n in common if not n.startswith(VISUAL)]]
            named=dict(model.named_parameters());groups=[]
            for names,old_group in zip(new_names,old_opt['param_groups']):
                groups.append(dict({k:copy.deepcopy(v) for k,v in old_group.items() if k!='params'},params=[named[n] for n in names]))
            optimizer=torch.optim.AdamW(groups)
            remapped=optimizer.state_dict();mapping=[]
            for names,group in zip(new_names,remapped['param_groups']):
                for name,new_id in zip(names,group['params']):
                    old_id=old_ids[name]
                    if old_id in old_opt['state']:remapped['state'][new_id]=copy.deepcopy(old_opt['state'][old_id])
                    mapping.append(dict(name=name,original_optimizer_id=old_id,new_optimizer_id=new_id,state_inherited=old_id in old_opt['state']))
            inactive={}
            if role=='A1':inactive=dict(posterior_weight_hh=model.posterior.weight_hh.numel(),
                imagination_weight_hh=model.imagination.weight_hh.numel(),imagination_hidden_input_columns=model.imagination.weight_ih[:,:128].numel())
            count=sum(p.numel() for p in model.parameters())
            lineage=dict(schema='single-frame-grounding-equivalent-ablation-initialization-v1',parent=str(parent),parent_sha256=parent_sha,
                role=role,variant_helper_sha256=sha(VARIANT),historical_single_frame_grounding=historical,
                shared_inherited_grounding_updates=5000,own_grounding_optimizer_updates=0,own_world_optimizer_updates=0,
                no_new_optimizer_step_performed=True,sampler_RNG_and_Adam_moments_inherited=True,
                common_pretrained_weights_bitwise_equal=initial_equal,single_frame_loss_bitwise_equal=equal_loss,
                single_frame_common_gradients_bitwise_equal=gradient_equal,compared_parameter_tensors=compared,
                scope='Initialization only; the named ablation must independently train all300 joint updates before evaluation')
            incoming['training_protocol'].update(logical_parameters=count,resident_parameters=count,active_parameters=count-sum(inactive.values()),
                structurally_inactive_resident_elements=inactive,trainable_parameters=count,
                initialization='Shared matched single-frame grounding; no Task1 or legacy dynamics weights; own joint updates start at zero',
                resume_amendment=lineage)
            incoming['resume']['optimizer']=remapped
            incoming['resume']['pending_gradients']={};incoming['resume']['pending_rows']=[]
            incoming['shared_pretraining_lineage']=lineage
            incoming['state_dict']={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            root=D/'parents'/role;root.mkdir(parents=True)
            torch.save(incoming,root/'checkpoint.pt')
            (root/'LINEAGE.json').write_text(json.dumps(lineage,indent=2)+'\n')
            (root/'OPTIMIZER_NAME_MAPPING.json').write_text(json.dumps(mapping,indent=2)+'\n')
            parents[role]=dict(path=str(root/'checkpoint.pt'),sha256=sha(root/'checkpoint.pt'),lineage_path=str(root/'LINEAGE.json'),
                lineage_sha256=sha(root/'LINEAGE.json'),inherited_grounding_updates=5000,actual_own_new_optimizer_updates=0)
            reports.append(dict(role=role,loss_bitwise_equal=equal_loss,common_gradients_bitwise_equal=gradient_equal,
                compared_parameter_tensors=compared,logical_parameters=count,active_parameters=count-sum(inactive.values())))
            del model,current,optimizer,incoming
            save(completed=reports)
        ready=dict(phase='shared_grounding_equivalence_passed_and_initialization_parents_frozen',parents=parents,
            source_manifest_sha256=ready['source_manifest_sha256'],runtime_manifest_sha256=protocol['runtime_manifest_sha256'],
            variant_helper_path=str(VARIANT),variant_helper_sha256=sha(VARIANT),qualification=reports,
            actual_new_optimizer_updates=0,formal_training_results_created=False)
        (D/'READY.json').write_text(json.dumps(ready,indent=2)+'\n')
        save(phase='complete',readiness=ready)
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
