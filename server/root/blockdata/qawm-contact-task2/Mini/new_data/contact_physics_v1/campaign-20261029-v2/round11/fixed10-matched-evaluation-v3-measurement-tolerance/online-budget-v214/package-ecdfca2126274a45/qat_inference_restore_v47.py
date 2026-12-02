"""Restore complete QAT tensors with explicit recipe/profile/source provenance."""
from pathlib import Path
import hashlib,importlib.util,json,sys


def restore_quantized(payload,*,runtime_path,runtime_sha256,quantization_source,
                      quantization_source_manifest_sha256,teacher_checkpoint_sha256,
                      expected_recipe,profile,device='cpu',backend='tensor',
                      allow_engineering_untrained=False):
    if profile not in ['FP16','W8A8']:raise ValueError('Explicit measured neural profile required')
    if payload.get('quantization_architecture')!='full-task-switchable-master-v1':
        raise ValueError('Complete switchable full-model checkpoint required')
    protocol=payload.get('training_protocol',{});qp=payload.get('qat_training_protocol',{})
    if protocol.get('variant_id')!='M0':raise ValueError('QAT deployment requires the complete M0 model')
    teacher=payload.get('teacher_checkpoint_sha256',qp.get('teacher_checkpoint_sha256'))
    if teacher!=teacher_checkpoint_sha256:raise ValueError('QAT teacher lineage differs')
    actual=payload.get('actual_qat_optimizer_updates')
    if not isinstance(actual,int) or actual<0:raise ValueError('Actual QAT counter required')
    engineering=bool(allow_engineering_untrained and payload.get('engineering_only') is True)
    if not engineering:
        if expected_recipe not in ['ordinary','contact','PTQ'] or payload.get('qat_recipe')!=expected_recipe:
            raise ValueError('An explicitly identified registered recipe is required')
        if expected_recipe=='PTQ':
            accepted=payload.get('calibration',{}).get('accepted',{})
            required=qp.get('calibration_windows_per_H',0)
            if actual!=0 or required<1 or any(accepted.get(h,accepted.get(str(h),0))<required for h in [1,5,10]):
                raise ValueError('PTQ requires actual train-only calibration and zero QAT updates')
        elif actual!=300:
            raise ValueError('The registered QAT update budget is incomplete')
        if any(payload.get('profile_updates',{}).get(p)!=actual for p in ['FP16','W8A8']):
            raise ValueError('Paired-profile QAT update counters differ')
    counts=qp.get('teacher_float_counts',{})
    phases=counts.get('float_phase_updates',{})
    if any(phases.get('H'+str(h))!=100 for h in [1,5,10]):
        raise ValueError('Incomplete actual float-teacher budgets')
    if int(payload['state_dict']['qat_optimizer_steps'])!=actual:
        raise ValueError('QAT tensor counter differs from checkpoint metadata')
    if int(payload['state_dict']['world_optimizer_steps'])!=counts['float_world_optimizer_steps']:
        raise ValueError('QAT must preserve the actual float-world counter')
    root=Path(quantization_source).resolve();manifest=root/'source-manifest.json'
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(manifest)!=quantization_source_manifest_sha256:raise ValueError('Quantization source manifest changed')
    for name,digest in json.loads(manifest.read_text())['files'].items():
        path=(root/name).resolve()
        if root not in path.parents or sha(path)!=digest:raise ValueError('Quantization source changed:'+name)
    name='verified_qawm_quant_profiles_'+sha(root/'profiles.py')[:16]
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,root/'profiles.py');quant=importlib.util.module_from_spec(spec)
        sys.modules[name]=quant;spec.loader.exec_module(quant)
    else:quant=sys.modules[name]
    from full_model import FullVisualQAWMContact,restore_full_model
    def builder(cfg,variant):
        if variant!='M0':raise ValueError('Wrong quantized variant')
        model=FullVisualQAWMContact(cfg);quant.prepare_switchable(model);return model
    model=restore_full_model(payload,runtime_path=runtime_path,runtime_sha256=runtime_sha256,
        device=device,backend=backend,variant_builder=builder).eval()
    quant.calibration_mode(model,False);quant.set_precision_profile(model,profile)
    count=sum(p.numel() for p in model.parameters())
    if count!=protocol['logical_parameters']:raise ValueError('QAT neural parameter inventory changed')
    if model._qat_metadata['quantized_operators']!=payload['quantization_metadata']['quantized_operators']:
        raise ValueError('Restored quantized-operator inventory differs')
    receipt=dict(schema='qawm-complete-QAT-inference-restore-v47',recipe=expected_recipe,
        neural_profile=profile,logical_parameters=count,
        actual_QAT_optimizer_updates=actual,float_teacher_counts=counts,
        teacher_checkpoint_sha256=teacher,quantization_source_manifest_sha256=quantization_source_manifest_sha256,
        quantized_operator_count=len(model._qat_metadata['quantized_operators']),
        observation_precision='FP32',physical_state_and_score_precision='FP32',
        non_neural_internal_QP_arithmetic='unchanged registered runtime',
        true_integer_engine=False,full_architecture_retained=True,
        original_qualification_flags_preserved=True,engineering_only=engineering)
    model._qat_deployment_receipt=receipt
    return model,receipt
