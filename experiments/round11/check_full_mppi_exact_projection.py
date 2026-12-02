"""Actual full MPPI engine comparison on a retained public development frame.

No SDK, action execution, training update or standalone latency claim. Both
engines use the same complete learned model, belief, actions and RNG state.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import traceback

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-source', required=True)
    p.add_argument('--runtime', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'status.json').exists():
        raise RuntimeError('Retain an existing numerical comparison')
    started = time.time()
    status = dict(phase='setup', formal=False, SDK_jobs_started=0, actions_executed=0,
                  optimizer_updates=0, standalone_latency_claim=False)

    def save(**values):
        status.update(values, epoch=time.time(), elapsed_s=time.time()-started)
        tmp = a.output/'status.pending'
        tmp.write_text(json.dumps(status, indent=2)+'\n')
        tmp.replace(a.output/'status.json')

    save()
    try:
        torch.set_num_threads(2)
        B = Path('/opt/qawm-contact')
        from full_model import restore_full_model
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        checkpoint = B/'round11/H1-complete-native-replay-v18/checkpoint.pt'
        expected = 'a33600858276a8115fa02cf41f4d34c1e952d9ac60df3934a123874d5335872a'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Fixed development checkpoint differs')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = restore_full_model(payload, runtime_path=a.runtime,
            runtime_sha256='794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
            device='cuda:0', backend='tensor').eval()
        if sum(v.numel() for v in model.parameters()) != 1098888:
            raise RuntimeError('The complete visual contact-graph model is required')
        reference = copy.deepcopy(model.physics)
        reference._normal_projection_graph_enabled = False
        import load_aware_step
        handle = load_aware_step._normal_projection_graph_handle
        raw = torch.load(B/'round11/development-native-v19-replay-v1/observations/public-observation-000.pt',
                         map_location='cpu', weights_only=True)
        o = PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()}, model.cfg.image_size)
        with torch.no_grad():
            belief = model.observe(o, initial_velocity_is_known_zero=True)
        file = B/'formal-main-campaign-v1/formal_mppi.py'
        if hashlib.sha256(file.read_bytes()).hexdigest() != '0f00c0b028f300269385655a24db5ce0516df28f1ffe99ad03fe027a28afc683':
            raise RuntimeError('Audited MPPI scoring/selection changed')
        spec = importlib.util.spec_from_file_location('actual_numeric_full_mppi', file)
        mppi = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mppi
        spec.loader.exec_module(mppi)

        class DevelopmentMPPI(mppi.FormalMPPI):
            def _check_ready(self, b):
                if self.model.training or len(b.hidden) != 1 or int(self.model.world_optimizer_steps) <= 0:
                    raise RuntimeError('One trained eval-mode full development model required')
                if self.qualification != dict(scope='development_diagnostic_execution', decision='allow_attempt'):
                    raise RuntimeError('Explicit numeric development scope required')
                if not bool(b.geometry_valid.all() and b.velocity_valid.all()):
                    raise RuntimeError('Actual learned geometry/velocity is not ready')
                confidence = torch.cat((b.object_confidence, b.goal_confidence), -1)
                if not bool(torch.isfinite(confidence).all() and (confidence >= self.model.cfg.geometry_confidence_gate).all()):
                    raise RuntimeError('Actual learned visual confidence is invalid')

        completed_plan_graph_counts = []
        planner = DevelopmentMPPI(model, budget=mppi.MPPIBudget(horizon=5, candidates=16, iterations=1),
            qualification=dict(scope='development_diagnostic_execution', decision='allow_attempt'),
            record_callback=lambda record: completed_plan_graph_counts.append(handle.calls))
        from return_scale_mppi import install as install_scale
        install_scale(planner)
        from first_plan_executor_agreement import install as install_check
        policy = SimpleNamespace(model=model, planner=planner, _reference_physics=reference)
        install_check(policy, reference, a.output/'FULL_MPPI_AGREEMENT.json')
        save(phase='actual_reference_then_accelerated_H5_K16_I1',
             checkpoint_sha256=expected, parent_phase_updates=payload['resume']['phase_updates'],
             logical_parameters=1098888, geometry_valid=belief.geometry_valid.tolist(),
             GPU=torch.cuda.get_device_name(0))
        action, record = planner.plan(belief, generator=torch.Generator(device='cuda:0').manual_seed(202610901))
        torch.cuda.synchronize()
        if handle.calls <= 0 or not handle.receipts or not all(v['accepted'] for v in handle.receipts.values()):
            raise RuntimeError('The actual new normal-graph engine was not exercised')
        if len(completed_plan_graph_counts) != 2 or completed_plan_graph_counts[0] != 0 or completed_plan_graph_counts[1] <= 0:
            raise RuntimeError('Reference must stay raw and the candidate must actually use normal graphs')
        proof = dict(accepted=True, normal_projection_graph_calls=handle.calls,
            encountered_calls=handle.encountered_calls, enabled_calls=handle.enabled_calls,
            actual_signature_checks=handle.receipts, routing=handle.routing,
            completed_plan_graph_counts=completed_plan_graph_counts,
            complete_model_parameters=1098888, checkpoint_sha256=expected,
            source_backend='canonical-runtime-v17-exact-normal-graph',
            full_MPPI_receipt=str(a.output/'FULL_MPPI_AGREEMENT.json'),
            first_action=action.cpu().tolist(), returned_mean_re_evaluated=record['returned_mean_re_evaluated'],
            formal=False, native_success_claimed=False, actions_executed=0, optimizer_updates=0,
            each_completed_teacher_requires_a_new_full_MPPI_first_input_check=True,
            standalone_latency_claim=False, epoch=time.time())
        (a.output/'ACTIVATION_PROOF.json').write_text(json.dumps(proof, indent=2)+'\n')
        save(phase='complete', **{k:v for k,v in proof.items() if k != 'epoch'})
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
