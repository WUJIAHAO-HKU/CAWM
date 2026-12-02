"""Compare full admitted MPPI with/without exact detached geometry-rank reuse."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
R=ROOT.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    binding=read(ROOT/'BINDINGS.json')
    for name,digest in read(ROOT/'SOURCE_MANIFEST.json')['files'].items():
        if Path(name).name!=name or sha(ROOT/name)!=digest:
            raise RuntimeError('The numerical check source changed: '+name)
    for value in binding['inputs'].values():
        if sha(value['path'])!=value['sha256']:
            raise RuntimeError('A bound numerical check input changed: '+value['path'])
    plan=read(Path(binding['inputs']['plan']['path']))
    sys.path[:0]=[str(ROOT),plan['model_source']['path'],plan['runtime']['path'],
                  plan['framework']['path'],binding['normal_graph_source']]
    # Also make status writes robust on this shared filesystem; the scope is
    # this numerical check only, with a byte-verified renamed destination.
    sys.path.append(str(R/'operations/cohort-io-resume-v3'))
    import retry_cohort_io as io
    io.ALLOWED=(*io.ALLOWED,str(ROOT)+'/')
    io.install()
    out=ROOT/'result'
    out.mkdir(exist_ok=False)
    started=time.time()
    state=dict(phase='setup',pid=os.getpid(),formal=False,SDK_jobs_started=0,
               actions_executed=0,optimizer_updates=0,standalone_latency_claim=False)
    def save(**values):
        state.update(values,epoch=time.time(),elapsed_s=time.time()-started)
        p=out/'status.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'status.json')
    save()
    try:
        import torch
        torch.set_num_threads(2)
        from full_model import restore_full_model
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        from coupled_friction_completion_candidate import install as friction
        from normal_projection_history_candidate import install as history
        from consistent_residual_certificate_candidate import install as cone
        from joint_contact_velocity_candidate import install as jaw
        from normal_projection_graph_candidate import install as normal_graph
        from normal_rank_cache_candidate import install as rank_cache,statistics
        payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
        for name,digest in payload['contact_recovery_provenance']['source_files'].items():
            if sha(ROOT/name)!=digest:
                raise RuntimeError('The contact helper differs from the actual checkpoint: '+name)
        model=restore_full_model(payload,runtime_path=plan['runtime']['path'],
            runtime_sha256=plan['runtime']['sha256'],device='cuda:0',backend='tensor').eval()
        if sum(p.numel() for p in model.parameters())!=1098888:
            raise RuntimeError('Full1098888-parameter learned model required')
        for installer in [friction,history,cone,jaw]:installer(model)
        normal_handle=normal_graph(model)
        reference=copy.deepcopy(model.physics)
        reference._normal_rank_cache_enabled=False
        rank_binding=rank_cache(model)
        raw=torch.load(binding['inputs']['observation']['path'],map_location='cpu',weights_only=True)
        observation=PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()},512)
        with torch.no_grad():belief=model.observe(observation,initial_velocity_is_known_zero=True)
        spec=importlib.util.spec_from_file_location('rank_cache_actual_mppi',plan['planner']['path'])
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        class DevelopmentMPPI(module.FormalMPPI):
            def _check_ready(self,b):
                if self.model.training or len(b.hidden)!=1 or int(self.model.world_optimizer_steps)<=0:
                    raise RuntimeError('An actual trained full eval model is required')
                if self.qualification!=dict(scope='development_diagnostic_execution',decision='allow_attempt'):
                    raise RuntimeError('This check has no formal execution authorization')
                if not bool(b.geometry_valid.all() and b.velocity_valid.all()):
                    raise RuntimeError('Learned geometry/velocity gate failed')
                confidence=torch.cat((b.object_confidence,b.goal_confidence),-1)
                if not bool(torch.isfinite(confidence).all() and (confidence>=self.model.cfg.geometry_confidence_gate).all()):
                    raise RuntimeError('Learned visual confidence gate failed')
        completed=[]
        planner=DevelopmentMPPI(model,budget=module.MPPIBudget(horizon=5,candidates=16,iterations=1),
            qualification=dict(scope='development_diagnostic_execution',decision='allow_attempt'),
            record_callback=lambda record:completed.append(dict(normal_graph_calls=normal_handle.calls,rank_cache=statistics())))
        from return_scale_mppi import install as scale
        scale(planner)
        from first_plan_executor_agreement import install as agreement
        policy=SimpleNamespace(model=model,planner=planner,_reference_physics=reference)
        agreement(policy,reference,out/'FULL_MPPI_AGREEMENT.json')
        save(phase='same_full_MPPI_reference_then_exact_rank_reuse',checkpoint=plan['checkpoint'],
             parent_updates=payload['resume']['phase_updates'],logical_parameters=1098888,
             GPU=torch.cuda.get_device_name(0),architecture_unchanged=True,rank_source=rank_binding)
        action,record=planner.plan(belief,generator=torch.Generator(device='cuda:0').manual_seed(202610901))
        torch.cuda.synchronize()
        proof=read(out/'FULL_MPPI_AGREEMENT.json')
        stats=statistics();hits=sum(v['hits'] for v in stats)
        accepted=(proof['phase']=='accepted' and proof['max_action_difference']==0.
            and proof['candidate_and_mean_feasibility_equal'] and hits>0 and len(completed)==2)
        admission=dict(phase='qualified_for_native_inference_only' if accepted else 'not_admitted',
            source_manifest_sha256=sha(ROOT/'SOURCE_MANIFEST.json'),rank_source=rank_binding,
            full_MPPI_proof=dict(path=str(out/'FULL_MPPI_AGREEMENT.json'),sha256=sha(out/'FULL_MPPI_AGREEMENT.json')),
            rank_cache=stats,normal_projection_graph_calls=normal_handle.calls,completed_plans=completed,
            first_action=action.cpu().tolist(),neural_parameters=1098888,training_or_QAT_backend_admitted=False,
            actual_complete_teacher_first_input_check_still_required=True,
            formal_Task2_success_claimed=False,standalone_latency_claim=False,epoch=time.time())
        p=ROOT/'ADMISSION.json';p.write_text(json.dumps(admission,indent=2)+'\n')
        save(phase='complete',admission=admission)
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
