"""Untimed full B4/H10 gradient/update check on frozen TRAIN data only.

Run in separate reference and candidate processes under the admitted v18
backend. Results are development execution checks, never formal training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-source', required=True)
    p.add_argument('--runtime', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--projection-variant', choices=('reference', 'candidate'), required=True)
    p.add_argument('--check-entry', action='store_true')
    a = p.parse_args()
    root = a.output.parent
    if (a.output/'status.json').exists() or (a.output/'numerical-evidence.pt').exists():
        raise RuntimeError('Preserve an existing scientific attempt instead of overwriting it')
    # The immutable backend launcher creates its stack-log directory first.
    a.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    status = dict(phase='setup', pid=os.getpid(), variant=a.projection_variant,
                  formal=False, executed_actions=0, actual_optimizer_updates=0,
                  horizon=10, effective_batch=4, inference_benchmark=False)

    def save(**values):
        status.update(values, epoch=time.time(), elapsed_s=time.time()-started)
        tmp = a.output/'status.tmp'
        tmp.write_text(json.dumps(status, indent=2)+'\n')
        tmp.replace(a.output/'status.json')

    save()
    if a.check_entry:
        save(phase='launcher_entry_verified', GPU_jobs_started=0,
             full_model_check_executed=False, precreated_stack_log_directory_accepted=True)
        return
    try:
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.set_per_process_memory_fraction(.85, 0)
        from full_model import restore_full_model
        from joint_data import PublicJointEpisodes
        from joint_objective import batch_windows, full_joint_objective, DEFAULT_WEIGHTS
        from training_recipe import phase_hyperparameters,geometry_weight
        bindings = json.loads((root/'BINDINGS.json').read_text())
        checkpoint = Path(bindings['checkpoint']['path'])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != bindings['checkpoint']['sha256']:
            raise RuntimeError('Frozen development preflight parent changed')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = restore_full_model(payload, runtime_path=a.runtime,
            runtime_sha256=bindings['runtime_manifest_sha256'], device='cuda:0', backend='tensor').train()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        if sum(v.numel() for v in model.parameters()) != 1098888:
            raise RuntimeError('Complete architecture required')
        import load_aware_step
        graph=load_aware_step._normal_projection_graph_handle
        adjoint=None
        if a.projection_variant == 'candidate':
            from selected_normal_adjoint_candidate import install as install_selected_adjoint
            adjoint=install_selected_adjoint(model)
        b = bindings['data']
        data = PublicJointEpisodes(b['dataset']['path'], b['dataset']['sha256'],
            b['labels']['path'], b['labels']['sha256'], b['quality']['path'], b['quality']['sha256'],
            events=b['events']['path'], event_sha=b['events']['sha256'],
            reward_sidecar=b['rewards']['path'], reward_sha=b['rewards']['sha256'])
        episodes = {str(e['entry']['episode_id']): e for e in data.episodes}
        keys = [('2026111401', 1), ('2026111402', 1), ('2026111402', 2), ('2026111404', 0)]
        selected = [(episodes[e], start) for e, start in keys]
        if any(e['entry']['split'] != 'train' for e, start in selected):
            raise RuntimeError('Only TRAIN windows may enter a development optimizer check')
        hp = phase_hyperparameters(payload['training_protocol']['training_recipe'], 'H10')
        prefix = ('vision.', 'visibility_head.', 'orientation_head.', 'node_roi_project.', 'edge_roi_project.')
        optimizer = torch.optim.AdamW([
            dict(params=[v for n, v in model.named_parameters() if n.startswith(prefix)], lr=hp['vision_learning_rate']),
            dict(params=[v for n, v in model.named_parameters() if not n.startswith(prefix)], lr=hp['other_learning_rate'])],
            weight_decay=hp['weight_decay'])
        window = batch_windows(selected, 3, 10)
        weights = DEFAULT_WEIGHTS.copy()
        weights['raw_neural_CAD_nonpenetration'] = geometry_weight(payload['training_protocol']['training_recipe'],'H10',payload['resume']['phase_updates']['H10'])
        save(phase='full_B4_H10_forward', selected=keys,
             parent_phase_updates=payload['resume']['phase_updates'],
             all_learned_groups_trainable=True, saved_tensor_offload=False,
             checkpoint=bindings['checkpoint'], logical_parameters=1098888,
             GPU=torch.cuda.get_device_name(0))
        torch.cuda.synchronize();forward_started=time.perf_counter()
        loss, motion_support, stats = full_joint_objective(model, window, 0, 3, 10, 'cuda:0', weights)
        torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_started
        if loss is None:
            raise RuntimeError('Full training objective rejected selected windows: '+str(stats))
        offsets = stats.get('offsets', [])
        if (len(offsets) != 10 or [x['offset'] for x in offsets] != list(range(1, 11))
            or any(len(x['physics_and_QA_valid']) != 4 or not all(x['physics_and_QA_valid']) for x in offsets)):
            raise RuntimeError('All four rows must pass every H10 control')
        if not bool(motion_support.all()) or not bool(torch.isfinite(loss)):
            raise RuntimeError('Finite complete motion supervision required')
        save(phase='full_B4_H10_backward', loss=float(loss.detach()), stats=stats)
        torch.cuda.synchronize();backward_started=time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        backward_seconds=time.perf_counter()-backward_started
        if adjoint is not None and adjoint.backward_calls<=0:raise RuntimeError('Selected adjoint was not exercised')
        gradients = {}
        evidence = {}
        before = {n: v.detach().clone() for n, v in model.named_parameters()}
        for n, v in model.named_parameters():
            if v.grad is not None and not bool(torch.isfinite(v.grad).all()):
                raise RuntimeError('Nonfinite gradient: '+n)
            gradients[n] = None if v.grad is None else v.grad.detach().cpu().clone()
            g = evidence.setdefault(n.split('.')[0], dict(tensors=0, nonzero_gradient_tensors=0, changed_tensors=0))
            g['tensors'] += 1
            g['nonzero_gradient_tensors'] += int(v.grad is not None and bool(v.grad.abs().max() > 0))
        if len(evidence) != 18 or any(v['nonzero_gradient_tensors'] == 0 for v in evidence.values()):
            raise RuntimeError('All 18 active learned groups must receive nonzero finite gradients')
        torch.nn.utils.clip_grad_norm_(model.parameters(), payload['training_protocol']['training_recipe']['gradient_clip_norm'])
        optimizer.step()
        for n, v in model.named_parameters():
            evidence[n.split('.')[0]]['changed_tensors'] += int(not torch.equal(before[n], v.detach()))
        if any(v['changed_tensors'] == 0 for v in evidence.values()):
            raise RuntimeError('Every active learned group must change in the optimizer check')
        counts = dict(normal_projection_graph_calls=0, actual_signature_checks={}) if graph is None else dict(
            normal_projection_graph_calls=graph.calls, encountered_calls=graph.encountered_calls,
            enabled_calls=graph.enabled_calls, routing=graph.routing, actual_signature_checks=graph.receipts)
        if graph is not None and (graph.calls <= 0 or not graph.receipts or
                                  not all(v['accepted'] for v in graph.receipts.values())):
            raise RuntimeError('Actual GPU projection routing was not proved')
        torch.save(dict(gradients=gradients, parameters={n: v.detach().cpu() for n, v in model.named_parameters()},
                        loss=loss.detach().cpu(), stats=stats, evidence=evidence), a.output/'numerical-evidence.pt')
        save(phase='complete', actual_optimizer_updates=1, evidence=evidence,
             selected_normal_adjoint=None if adjoint is None else adjoint.snapshot(),
             training_call_timing=dict(forward_s=forward_seconds,backward_s=backward_seconds,scope='Full B4/H10 QA; includes first signature checks'),
             peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(), **counts)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
