"""Prepare a separate precision-aware native package; no trial is launched."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
CODE=r"""
from pathlib import Path
import hashlib,json,shutil,time
S=Path(SPATH);base=S/'package-release-pruning-v42';pkg=S/'package-QAT-deployment-v48'
shutil.copytree(base,pkg)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
helper=S/'qat_inference_restore_v47.py';shutil.copy2(helper,pkg/helper.name)
# The original variant constructor and tensor-count checks are retained.
p=pkg/'variant_inference_factory_v2.py';s=p.read_text()
anchor="            expected_variant,device='cpu',backend='tensor',allow_observer_migration=False):"
assert s.count(anchor)==1
s=s.replace(anchor,"            expected_variant,device='cpu',backend='tensor',allow_observer_migration=False,quantization=None):")
anchor="    model=restore_full_model(payload,runtime_path=runtime_path,runtime_sha256=runtime_sha256,"
assert s.count(anchor)==1
branch='''    if payload.get('quantization_architecture'):
        if actual!='M0' or not quantization:raise RuntimeError('Explicit full-M0 quantization binding required')
        from qat_inference_restore_v47 import restore_quantized
        model,receipt=restore_quantized(payload,runtime_path=runtime_path,runtime_sha256=runtime_sha256,
            quantization_source=quantization['source']['path'],
            quantization_source_manifest_sha256=quantization['source']['sha256'],
            teacher_checkpoint_sha256=quantization['teacher_checkpoint_sha256'],
            expected_recipe=quantization['recipe'],profile=quantization['profile'],device=device,backend=backend)
        def set_shared_profile(target,profile):
            if profile not in ('FP32','FP16','W8A8'):raise ValueError('Unknown shared neural profile')
            target._precision_state.profile=profile
        model._qat_shared_profile_setter=set_shared_profile
        if payload['resume']['phase_updates']!=receipt['float_teacher_counts']['float_phase_updates']:
            raise RuntimeError('Deployment float counts differ from actual teacher')
        inventory=dict(variant=actual,model_class=type(model).__name__,graph_class=type(model.graph).__name__,
            posterior_class=type(model.posterior).__name__,neural_parameters=receipt['logical_parameters'],
            trained_active_parameters=protocol.get('active_parameters'),actual_training_updates=payload['resume']['phase_updates'],
            variant_helper_sha256=variant_helper_sha256,checkpoint_not_relabelled=True,quantization=receipt)
        return model,inventory
'''
s=s.replace(anchor,branch+anchor);compile(s,str(p),'exec');p.write_text(s)
p=pkg/'diagnostic_policy.py';s=p.read_text()
anchor="    if plan.get('budget')!=FIXED_BUDGET:raise RuntimeError('Common search budget changed')"
assert s.count(anchor)==1
s=s.replace(anchor,"    expected_budget=dict(FIXED_BUDGET,profile=plan.get('quantization',{}).get('profile','FP32'))\n    if plan.get('budget')!=expected_budget:raise RuntimeError('Common search budget changed')")
anchor="            expected_variant=plan['variant'],device=device,backend=plan.get('inference_backend','cudagraph'),"
assert s.count(anchor)==1
s=s.replace(anchor,"            expected_variant=plan['variant'],device=device,backend=plan.get('inference_backend','cudagraph'),quantization=plan.get('quantization'),")
anchor="self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**FIXED_BUDGET),mode=plan.get('prediction_mode','hybrid'),qualification=report)"
assert s.count(anchor)==1
s=s.replace(anchor,"self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**plan['budget']),mode=plan.get('prediction_mode','hybrid'),qualification=report,profile_setter=getattr(self.model,'_qat_shared_profile_setter',None))")
assert s.count("precision='FP32',batch=1)")==1
s=s.replace("precision='FP32',batch=1)","precision=plan['budget']['profile'],batch=1)")
assert s.count("budget=dict(FIXED_BUDGET),device=self.device")==1
s=s.replace("budget=dict(FIXED_BUDGET),device=self.device","budget=dict(self.planner.budget.__dict__),device=self.device")
compile(s,str(p),'exec');p.write_text(s)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['qat_inference_restore_v47.py','variant_inference_factory_v2.py','diagnostic_policy.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
v=dict(schema='qawm-native-QAT-package-blueprint-v48',epoch=time.time(),package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json')),
 accepts_complete_QAT_recipes=['ordinary','contact'],accepts_train_calibrated_zero_update_PTQ=True,
 profiles=['FP16','W8A8'],same_H5_K16_I1_search_budget=True,shared_weight_profile_setter_explicit=True,
 original_success_metric_and_physics_unchanged=True,no_trial_launched=True,
 true_integer_engine=False,scope='Actual PyTorch FP16 GEMMs or W8A8 fake-quantized neural rollout, with original FP32 physical state/score and existing internalFP64 QPs',
 checkpoint_requirement='Completed300paired QAT commits, or explicit zero-update calibrated PTQ; reject untrained engineering packages',
 source_transfer_and_real_checkpoint_qualification_pending=True,formal_SR=None)
save(S/'NATIVE_QAT_PACKAGE_V48.json',v)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'native_QAT_deployment_blueprint_v48_20261103.json',v)
print(json.dumps(v))
"""
if __name__=='__main__':
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  s.put(str(HERE/'qat_inference_restore_v47.py'),S+'/qat_inference_restore_v47.py')
  v=json.loads(execute(c,'python3 -c '+shlex.quote(CODE.replace('SPATH',repr(S))),timeout=25))
  (HERE/'NATIVE_QAT_PACKAGE_V48.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v))
 finally:s.close();c.close()
