"""Fresh single-package FP32 deployment; no fitted-pose observer or GT path."""
import importlib.util
import json
import sys
import time
from pathlib import Path

from evaluation_contract import FIXED_BUDGET,sha,verify_file,validate_complete_checkpoint


def verified_source(binding):
    root=Path(binding['path']).resolve()
    if sha(root/'source-manifest.json')!=binding['sha256']:
        raise ValueError('Source manifest changed:'+str(root))
    doc=json.loads((root/'source-manifest.json').read_text())
    for name,digest in doc['files'].items():
        file=(root/name).resolve()
        if not file.is_relative_to(root) or sha(file)!=digest:
            raise ValueError('Source file changed:'+name)
    return root


def import_file(name,binding):
    file=verify_file(binding)
    if name in sys.modules:
        raise RuntimeError('Use a fresh worker; evaluation module already imported:'+name)
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


class FloatPolicyPackage:
    def __init__(self,plan,*,device='cuda:0',qualification_only=False):
        import torch
        self.torch=torch;self.device=device;self.plan=plan;self.belief=None
        source=verified_source(plan['model_source']);verified_source(plan['runtime'])
        verified_source(dict(path=plan['framework_source'],sha256=plan['framework_manifest_sha256']))
        sys.path[:0]=[str(source),str(Path(plan['framework_source']).resolve()),str(Path(plan['runtime']['path']).resolve())]
        for name in ('full_model','joint_data','joint_losses','joint_objective'):
            if name in sys.modules:raise RuntimeError('Fresh package worker required: '+name)
        from full_model import ARCHITECTURE,restore_full_model
        if sha(sys.modules['full_model'].__file__)!=sha(source/'full_model.py'):
            raise RuntimeError('Stale neural source import')
        checkpoint=verify_file(plan['checkpoint'])
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        validate_complete_checkpoint(payload,plan)
        if payload.get('architecture')!=ARCHITECTURE:raise ValueError('Full neural architecture required')
        variant=None
        if plan['variant']!='M0':
            variants=import_file('ablation_variants',plan['ablation_helper'])
            if payload['training_protocol'].get('variant_helper_sha256')!=plan['ablation_helper']['sha256']:
                raise ValueError('Named ablation checkpoint/helper mismatch')
            variant=variants.build_variant
        backend=plan.get('inference_backend','cudagraph')
        if backend not in ('tensor','cudagraph') or plan.get('compile_geometry',False):
            raise ValueError('Use the fixed v6 backend with geometry compilation disabled')
        self.model=restore_full_model(payload,runtime_path=plan['runtime']['path'],
             runtime_sha256=plan['runtime']['sha256'],device=device,backend=backend,variant_builder=variant).eval()
        self.model.training_abort_on_invalid_chain=False
        mppi=import_file('formal_mppi',plan['planner'])
        self.planner=None
        if not qualification_only:
            qualification=json.loads(verify_file(plan['qualification']).read_text())
            scope='formal_validation' if plan['split']=='validation' else 'formal_final_test'
            if qualification.get('scope')!=scope:raise ValueError('Qualification split mismatch')
            for key,binding in [('checkpoint_sha256','checkpoint'),('sensor_contract_sha256','sensor_contract'),('model_source_sha256','model_source')]:
                if qualification.get(key)!=plan[binding]['sha256']:raise ValueError('Qualification binding mismatch:'+key)
            self.planner=mppi.FormalMPPI(self.model,budget=mppi.MPPIBudget(**FIXED_BUDGET),qualification=qualification)
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        self.PublicObservation=PublicObservation
        self.sync=lambda:torch.cuda.synchronize(device) if str(device).startswith('cuda') else None
        self.generator=torch.Generator(device=device)
        self.records=[]
        self.parameter_inventory=dict(logical_parameters=sum(p.numel() for p in self.model.parameters()),
             resident_PyTorch_parameters=sum(p.numel() for p in self.model.parameters()),
             resident_parameter_bytes=sum(p.numel()*p.element_size() for p in self.model.parameters()),
             resident_buffer_bytes=sum(p.numel()*p.element_size() for p in self.model.buffers()),
             per_module={name:sum(p.numel() for p in module.parameters()) for name,module in self.model.named_children()},
             engine_parameters=None,precision='FP32',batch=1)

    def reset(self,seed):
        self.belief=None
        if self.planner is not None:self.planner.reset()
        self.records=[];self.generator.manual_seed(int(seed))

    def prepare_public(self,observation):
        values=observation if isinstance(observation,dict) else observation.__dict__
        if set(values)!=set(self.PublicObservation.__dataclass_fields__):
            raise ValueError('Observation whitelist mismatch; no private fields accepted')
        values={k:v.to(self.device) for k,v in values.items()}
        return self.PublicObservation.from_dict(values,self.model.cfg.image_size)

    def act(self,observation):
        if self.planner is None:raise RuntimeError('Qualification-only model cannot choose or execute actions')
        # Input transfer is outside the explicitly GPU-ready deployed boundary.
        o=self.prepare_public(observation)
        self.sync();began=time.perf_counter()
        first=self.belief is None
        encoded=None;failure=None
        try:
            with self.torch.no_grad():
                self.belief=self.model.observe(o,self.belief,
                    initial_velocity_is_known_zero=first and self.plan.get('declared_stationary_reset_prior',False))
                self.sync();encoded=time.perf_counter()
                action,record=self.planner.plan(self.belief,generator=self.generator)
        except Exception as error:
            failure=error
        self.sync();finished=time.perf_counter()
        timing=dict(policy_ms=(finished-began)*1000,observe_ms=(encoded-began)*1000 if encoded is not None else None,
                    planning_ms=(finished-encoded)*1000 if encoded is not None else None,first_in_episode=first,batch=1,
                    scope='GPU-ready permitted input to GPU-ready action, CUDA-synchronized; excludes simulator/storage/bridge/D2H',
                    budget=dict(FIXED_BUDGET),device=self.device,deadline_ms=100,
                    deadline_missed=(finished-began)*1000>100,call_succeeded=failure is None,
                    inference_backend=self.model.integrated_physics_provenance['backend'],
                    cold_capture_included=first,outer_residual_repair_position_included=True)
        if encoded is None:timing['observe_ms']=(finished-began)*1000
        self.records.append(timing)
        if failure is not None:
            failure.policy_timing=timing
            raise failure
        return action,dict(timing=timing,planner=record)
