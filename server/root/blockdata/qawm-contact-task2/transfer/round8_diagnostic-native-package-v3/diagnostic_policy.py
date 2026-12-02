"""Full learned development package; actual measured receipts gate execution.

This package intentionally does not call the formal-complete checkpoint guard:
an explicitly identified intermediate model may run development after measured
component readiness. It never promotes the model's global qualification flags.
The MPPI sampling/update/scoring/returned-mean check is the frozen formal code.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys,time

FIXED_BUDGET=dict(horizon=10,candidates=128,iterations=2,noise_std=.35,
    temperature=1.,discount=.99,profile='FP32')
DEVELOPMENT_SEEDS=[202610901,202610902]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def verify_file(binding):
    if not isinstance(binding,dict) or not binding.get('path') or not binding.get('sha256'):
        raise RuntimeError('needs_bindings: immutable file and SHA required')
    p=Path(binding['path']).resolve()
    if sha(p)!=binding['sha256']:raise RuntimeError('File binding changed:'+str(p))
    return p

def verify_source(binding):
    root=Path(binding['path']).resolve()
    if sha(root/'source-manifest.json')!=binding['sha256']:raise RuntimeError('Source manifest changed')
    doc=json.loads((root/'source-manifest.json').read_text())
    for name,digest in doc.get('files',doc).items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise RuntimeError('Source file changed:'+name)
    return root

def import_file(name,binding):
    p=verify_file(binding)
    if name in sys.modules:raise RuntimeError('Fresh package process required:'+name)
    spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

def diagnostic_execution_receipt(plan):
    """Root authorizes attempts with measured training; precision remains unmet."""
    if plan.get('split')!='development' or plan.get('episode_seeds')!=DEVELOPMENT_SEEDS:
        raise RuntimeError('Only two preregistered development diagnostic seeds')
    if plan.get('budget')!=FIXED_BUDGET or (plan.get('decisions'),plan.get('stable_tail_controls'))!=(300,10):
        raise RuntimeError('Full original MPPI budget and endpoint horizon required')
    report=json.loads(verify_file(plan['diagnostic_execution_receipt']).read_text())
    if report.get('schema')!='qawm-measured-simulation-diagnostic-execution-v1' or report.get('scope')!='development_diagnostic_execution' or report.get('decision')!='allow_attempt':
        raise RuntimeError('Explicit root simulation diagnostic authorization required')
    if report.get('formal_qualification') is not False or report.get('meets_formal_precision_target') is not False or report.get('formal_SR') is not None:
        raise RuntimeError('Diagnostic scope must retain unmet formal precision and no formal SR')
    if report.get('permitted_seeds')!=DEVELOPMENT_SEEDS or report.get('budget')!={k:FIXED_BUDGET[k] for k in ('horizon','candidates','iterations','profile')}:
        raise RuntimeError('Diagnostic seed/budget authority mismatch')
    expected=dict(checkpoint_sha256=plan['checkpoint']['sha256'],model_source_sha256=plan['model_source']['sha256'],
        runtime_manifest_sha256=plan['runtime']['sha256'],sensor_contract_sha256=plan['sensor_contract']['sha256'],
        full_native_condition_sha256=plan['full_native_condition_sha256'],reset_catalogue_sha256=plan['reset_catalogue']['sha256'],
        protocol_sha256=plan['diagnostic_protocol']['sha256'])
    for key,value in expected.items():
        if report.get(key)!=value:raise RuntimeError('Actual diagnostic authorization binding mismatch:'+key)
    verify_file(plan['diagnostic_protocol'])
    if report.get('decisions')!=300 or report.get('stable_tail_controls')!=10:raise RuntimeError('Root diagnostic horizon mismatch')
    if int(report.get('actual_model_counters',{}).get('world_optimizer_steps',0))<1 or report.get('actual_perception_repair_updates')!=500:
        raise RuntimeError('Actual world training and fixed500 TRAIN repair required')
    reward=report.get('reward_head_training_evidence',{})
    proof=reward.get('first_actual_joint_update',{})
    for binding in (proof,reward['world33_parent']):
        mapped=plan.get('signed_path_remap',{}).get(binding['path'],binding['path'])
        verify_file(dict(binding,path=mapped))
    e=proof.get('evidence',{})
    if not (reward.get('passed') is True and reward.get('reward_weights_unchanged_through_perception_repair') is True
            and e.get('tensors',0)>0 and e.get('nonzero_gradient_tensors')==e.get('tensors') and e.get('changed_tensors')==e.get('tensors')
            and all(reward.get('actual_Adam_gradient_history',{}).values()) and reward.get('actual_Adam_gradient_history')):
        raise RuntimeError('Actually trained learned reward required; no analytic substitution')
    if report.get('all_learned_parameters_finite') is not True or report.get('native_initial_checks_required_before_first_action') is not True:
        raise RuntimeError('Finite learned parameters and real native initial checks required')
    return report

class DiagnosticPolicy:
    def __init__(self,plan,*,device='cuda:0'):
        report=diagnostic_execution_receipt(plan)
        source=verify_source(plan['model_source']);runtime=verify_source(plan['runtime'])
        framework=verify_source(plan['framework'])
        sys.path[:0]=[str(source),str(framework),str(runtime)]
        if any(name in sys.modules for name in ('full_model','joint_data','joint_losses','joint_objective')):
            raise RuntimeError('Use a fresh full-model process')
        import torch
        from full_model import ARCHITECTURE,restore_full_model
        if sha(sys.modules['full_model'].__file__)!=sha(source/'full_model.py'):
            raise RuntimeError('Stale full neural model import')
        payload=torch.load(verify_file(plan['checkpoint']),map_location='cpu',weights_only=True)
        if payload.get('training_protocol',{}).get('variant_id','M0')!='M0':
            raise RuntimeError('This development package is the full M0, not an implicit ablation')
        self.model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=plan['runtime']['sha256'],
            device=device,backend=plan.get('inference_backend','cudagraph'),
            allow_observer_migration=plan.get('allow_observer_migration') is True).eval()
        if sum(p.numel() for p in self.model.parameters())!=report['logical_parameters']:raise RuntimeError('Full learned model parameter inventory changed')
        self.model.training_abort_on_invalid_chain=False
        for name,value in report['actual_model_counters'].items():
            if int(getattr(self.model,name))!=value:raise RuntimeError('Actual restored counter differs:'+name)
        self.global_flags={k:bool(getattr(self.model,k)) for k in report['global_qualification_flags']}
        if self.global_flags!=report['global_qualification_flags']:raise RuntimeError('Restored global flags differ from measured package')
        mppi=import_file('measured_development_full_mppi',plan['planner'])
        # Only scope/readiness validation differs; inherited plan() is unchanged.
        class MeasuredDevelopmentMPPI(mppi.FormalMPPI):
            def _check_ready(inner,belief):
                if inner.model.training or len(belief.hidden)!=1:raise RuntimeError('One eval-mode native robot required')
                if int(inner.model.world_optimizer_steps)<=0:raise RuntimeError('No actual world updates')
                if inner.qualification.get('scope')!='development_diagnostic_execution' or inner.qualification.get('decision')!='allow_attempt':
                    raise RuntimeError('Explicit measured development readiness required')
                if not bool(belief.geometry_valid.all()):raise RuntimeError('Actual model geometry_valid is false')
                gate=inner.model.cfg.geometry_confidence_gate
                confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
                if not bool(torch.isfinite(confidence).all() and (confidence>=gate).all()):
                    raise RuntimeError('Current learned visual geometry invalid')
                if not bool(belief.velocity_valid.all()):
                    raise RuntimeError('Actual visual measurement-time velocity is unavailable')
        self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**FIXED_BUDGET),qualification=report)
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        self.PublicObservation=PublicObservation;self.torch=torch;self.device=device;self.plan=plan
        self.belief=None;self.generator=torch.Generator(device=device);self.records=[]
        self.sync=lambda:torch.cuda.synchronize(device) if str(device).startswith('cuda') else None
        self.parameter_inventory=dict(logical_parameters=sum(p.numel() for p in self.model.parameters()),
            resident_PyTorch_parameters=sum(p.numel() for p in self.model.parameters()),
            resident_parameter_bytes=sum(p.numel()*p.element_size() for p in self.model.parameters()),
            resident_buffer_bytes=sum(p.numel()*p.element_size() for p in self.model.buffers()),
            per_module={k:sum(p.numel() for p in v.parameters()) for k,v in self.model.named_children()},
            precision='FP32',batch=1)
        self.checkpoint_lineage=dict(architecture_in_checkpoint=payload.get('architecture'),loaded_architecture=ARCHITECTURE,
            explicit_observer_migration=self.model.observer_migration_report,
            actual_phase_counts=payload.get('resume',{}).get('phase_updates'),
            formal_complete_claimed=False,diagnostic_execution_receipt_sha256=plan['diagnostic_execution_receipt']['sha256'],
            formal_precision_target_met=False,known_development_accuracy=report['known_development_accuracy'])

    def reset(self,seed):
        if int(seed) not in DEVELOPMENT_SEEDS:raise RuntimeError('Developer seed outside registered pair')
        self.belief=None;self.planner.reset();self.records=[];self.generator.manual_seed(int(seed))

    def act(self,observation):
        values=observation if isinstance(observation,dict) else observation.__dict__
        if set(values)!=set(self.PublicObservation.__dataclass_fields__):raise RuntimeError('Strict public observation whitelist')
        o=self.PublicObservation.from_dict({k:v.to(self.device) for k,v in values.items()},self.model.cfg.image_size)
        first=self.belief is None;self.sync();start=time.perf_counter();encoded=None;error=None
        try:
            with self.torch.no_grad():
                self.belief=self.model.observe(o,self.belief,initial_velocity_is_known_zero=bool(first and self.plan.get('declared_stationary_reset_prior') is True))
                self.sync();encoded=time.perf_counter();action,record=self.planner.plan(self.belief,generator=self.generator)
        except Exception as caught:error=caught
        self.sync();finish=time.perf_counter()
        timing=dict(policy_ms=1000*(finish-start),observe_ms=1000*((encoded or finish)-start),
            planning_ms=None if encoded is None else 1000*(finish-encoded),first_in_episode=first,batch=1,
            scope='CUDA-synchronized permitted GPU-ready input to GPU-ready learned-MPPI action; excludes bridge/sim/storage/H2D',
            budget=dict(FIXED_BUDGET),device=self.device,deadline_ms=100,deadline_missed=1000*(finish-start)>100,
            call_succeeded=error is None,development_only=True,first_only_declared_stationary_reset_prior=bool(first and self.plan.get('declared_stationary_reset_prior')),
            later_missing_velocity_zero_filled=False)
        self.records.append(timing)
        after={k:bool(getattr(self.model,k)) for k in self.global_flags}
        if after!=self.global_flags:raise RuntimeError('Planning modified global qualification flags')
        if error is not None:error.policy_timing=timing;raise error
        record['authorization_scope']=record.pop('qualification_scope')
        return action,dict(timing=timing,planner=record)
