"""Atomic next-episode handoff after native numerical qualification, under its lease."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,signal,subprocess,time

S=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)

def main():
 p=argparse.ArgumentParser();p.add_argument('--proof',type=Path,required=True);a=p.parse_args()
 F=S/'precision-executor-v90';P=S/'package-precision-executor-v90';old=S/'static-clearance-v68'
 if (F/'START.json').exists():print(json.dumps(read(F/'START.json')));return
 proof=read(a.proof);rows=proof.get('rows',[])
 complete=proof.get('phase')=='complete' and len(rows)==10 and all(r.get('all_forward_tensors_bitwise_equal') for r in rows)
 timings=proof.get('steady',[]);left=[v['seconds'] for v in timings if v['executor']=='reference'];right=[v['seconds'] for v in timings if v['executor']=='fused']
 speedup=sum(left)/sum(right) if len(left)==len(right)==3 and sum(right)>0 else None
 use_fused=bool(complete and speedup is not None and speedup>=1.2 and all(x/y>=1.1 for x,y in zip(left,right)))
 prepared=read(S/'precision-score-v89/PREPARED.json')
 assert sha(Path(prepared['package']['path'])/'source-manifest.json')==prepared['package']['sha256']
 assert sha(prepared['CPU_objective_validation']['path'])==prepared['CPU_objective_validation']['sha256']
 assert sha(prepared['full_model_CPU_integration']['path'])==prepared['full_model_CPU_integration']['sha256']
 active=read(S/'ACTIVE_EVALUATION_FAMILY.json')
 assert active['path']==str(old),'Do not supersede an unreviewed different method'
 assert not read(old/'PUBLISHER_STATUS.json').get('published')
 assert not any((S/'jobs').glob('*-release-aligned-v39-H10/ASSIGNED-*.json'))
 assert not any((S/'jobs/M0-static-clearance-v68-development-H10').glob('ASSIGNED-*.json'))
 assert not P.exists(),'Preserve an interrupted preparation; use a reviewed new version'
 F.mkdir(exist_ok=True)
 shutil.copytree(prepared['package']['path'],P,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['fused_tiny_qp_candidate_v76.py','qualified_fused_executor_v90.py']:shutil.copy2(S/name,P/name)
 source=(P/'diagnostic_policy.py').read_text()+'''

class DiagnosticPolicy(DiagnosticPolicy):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        spec=json.loads(verify_file(plan['inference_executor_contract']).read_text())
        if str(device).startswith('cuda') and spec['fused_original_tiny_QP_enabled']:
            from qualified_fused_executor_v90 import install
            self._qualified_fused_execution=install(self,spec['native_numerical_proof'],verify_file)
'''
 compile(source,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(source)
 manifest=read(P/'source-manifest.json')
 for name in ['diagnostic_policy.py','fused_tiny_qp_candidate_v76.py','qualified_fused_executor_v90.py']:manifest['files'][name]=sha(P/name)
 manifest.update(schema='qawm-common-task-precision-and-qualified-executor-v90',prototype=prepared['package'],
  numerical_equations_and_NN_modules_unchanged=True,all_deployments_share_one_selected_executor=True)
 save(P/'source-manifest.json',manifest);package=bind(P/'source-manifest.json');package['path']=str(P)
 executor=dict(schema='qawm-common-inference-execution-contract-v90',fused_original_tiny_QP_enabled=use_fused,
  native_numerical_proof=bind(a.proof),native_engineering_speedup=speedup,
  selection='Require10bitwise-equivalent complete predictions+scores, mean gain>=1.2 and each paired gain>=1.1; otherwise retain original complete executor',
  all_physical_constraints_limits_substeps_and_iteration_counts_retained=True,NN_modules_and_weights_unchanged=True,
  source_sha256=sha(P/'fused_tiny_qp_candidate_v76.py'),publication_latency_claimed=False)
 save(F/'INFERENCE_EXECUTOR_CONTRACT.json',executor)
 for name in ['CAMPAIGN_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json','CONSTRAINT_CONTRACT.json']:shutil.copy2(old/name,F/name)
 campaign=read(F/'CAMPAIGN_CONTRACT.json')
 campaign.update(score_revision='precision-score-v89',parent_contract=bind(old/'CAMPAIGN_CONTRACT.json'),
  task_score_amendment='Retain the original3D goal and all geometric weights; add XY precision using the existing5um scale before any fresh independent tests')
 save(F/'CAMPAIGN_CONTRACT.json',campaign)
 base=read(old/'BASE_PLAN.json')
 base.update(package=package,development_source=package,policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'),
  fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),
  inference_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'))
 base['visual_task_potential'].update(source=bind(P/'visual_task_potential_v1.py'),CPU_validation=prepared['CPU_objective_validation'],
  scope='Add explicitXY precision using existing5um task scale; all learned heads and original geometric terms retained')
 save(F/'BASE_PLAN.json',base)
 cpu=read(S/'precision-score-v89/CPU_TEST_PLAN.json')
 for key in ['package','development_source','policy','diagnostic_policy','fixed10_campaign_contract','declared_tool_static_constraint','inference_executor_contract','visual_task_potential']:cpu[key]=base[key]
 save(F/'CPU_TEST_PLAN.json',cpu)
 test=(S/'precision-score-v89/full_model_cpu_integration.py').read_text().replace('qawm-full-model-task-precision-score-integration-CPU-v89','qawm-complete-precision-executor-CPU-v90')
 (F/'full_model_cpu_integration.py').write_text(test)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
 with (F/'full-model-cpu.log').open('w') as log:
  job=subprocess.run(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python',str(F/'full_model_cpu_integration.py')],env=env,
   stdout=log,stderr=subprocess.STDOUT,cwd='/opt/data/private/qawm_assembly',timeout=240)
 if job.returncode:raise RuntimeError((F/'full-model-cpu.log').read_text()[-5000:])
 base['static_constraint_integration_proof']=bind(F/'FULL_MODEL_CPU_INTEGRATION.json');save(F/'BASE_PLAN.json',base)
 protocol=read(old/'PROTOCOL.json');pilot_tag='M0-precision-executor-v90-development-H10'
 final_tags={v:v+'-precision-executor-v90-H10' for v in ['M0','A1','A2','A3']}
 protocol.update(schema='qawm-prospective-task-precision-matched-evaluation-v90',score_revision='precision-score-v89',epoch=time.time(),parent_protocol=bind(old/'PROTOCOL.json'),
  source_package=package,development_job=pilot_tag,formal_job_names=final_tags,integration_proof=base['static_constraint_integration_proof'],
  CPU_validation=prepared['CPU_objective_validation'],precision_score_CPU_validation=prepared['CPU_objective_validation'],numerical_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'),
  static_collision_contract=base['declared_tool_static_constraint'],
  numerical_executor='Original complete tensor equations with qualified tiny-QP fusion' if use_fused else 'Original complete tensor executor',
  original_fresh_test_seeds_retained=True,all_these_test_seeds_unconsumed=True,
  QAT_training_recipes_and_learned_return_ranking_loss_not_rewritten=True,
  QAT_evaluation_scope='All float/PTQ/QAT deployments share the new terminalXY cost; report ordering preservation for the actual deployed score separately from the unchanged training objective',
  formal_job_naming_retains_score_revision=None,formal_SR=None)
 save(F/'PROTOCOL.json',protocol)
 J=S/'jobs'/pilot_tag;J.mkdir(exist_ok=False);trained=S/'jobs/M0-synchronous-H10'
 for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
  if (trained/name).exists():shutil.copy2(trained/name,J/name)
 pilot=dict(base);pilot.update(variant='M0',deployment_id='M0',split='development',
  episode_seeds=read(F/'CAMPAIGN_CONTRACT.json')['development_seeds'],
  reset_catalogue=bind(S/'development-reset-catalogue.json'),reset_contract=bind(S/'development-reset-contract.json'),
  checkpoint=bind(J/'checkpoint.pt'),frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
  repaired_training_provenance=read(trained/'plan.json')['repaired_training_provenance'],trained_horizon=10,
  interim_training_progress=False,full_training_stage_complete=True,executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'))
 save(J/'plan.json',pilot)
 # Rebind only unassigned quantized plans; their checkpoint/seed/profile remains identical.
 migrated=[]
 for target in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
  assert not list(target.glob('ASSIGNED-*.json'))
  q=read(target/'plan.json');save(target/'PLAN_BEFORE_PRECISION_V90.json',q)
  for key in ['package','development_source','policy','diagnostic_policy','fixed10_campaign_contract','declared_tool_static_constraint','inference_executor_contract','visual_task_potential','static_constraint_integration_proof']:q[key]=base[key]
  q.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
  save(target/'plan.json',q);migrated.append(target.name)
 publisher=(S/'static_clearance_publisher_v69.py').read_text()
 publisher=publisher.replace("F=S/'static-clearance-v68'","F=S/'precision-executor-v90'")
 publisher=publisher.replace('M0-static-clearance-v68-development-H10',pilot_tag)
 publisher=publisher.replace("variant+'-release-aligned-v39-H10'","variant+'-precision-executor-v90-H10'")
 publisher=publisher.replace('qawm-static-collision-test-publisher-v69','qawm-task-precision-matched-publisher-v90')
 publisher_path=S/'precision_evaluation_publisher_v90.py';compile(publisher,str(publisher_path),'exec');publisher_path.write_text(publisher)
 oldpid=read(old/'START.json')['publisher_pid'];cmd=Path('/proc')/str(oldpid)/'cmdline'
 if cmd.exists():
  assert b'static_clearance_publisher_v69.py' in cmd.read_bytes();os.kill(oldpid,signal.SIGTERM)
 save(F/'PREVIOUS_ACTIVE_FAMILY.json',active)
 pointer=dict(schema='qawm-active-immutable-evaluation-family-control-v93',path=str(F),package=package,
  static_constraint=base['declared_tool_static_constraint'],development_job=pilot_tag,formal_job_names=final_tags,epoch=time.time())
 save(S/'ACTIVE_EVALUATION_FAMILY.json',pointer)
 save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=package,formal_test_requires_repaired_training_provenance=True,
  reason='Prospective sharedXY precision and numerically qualified original-function execution; old assigned episodes preserved',protocol=bind(F/'PROTOCOL.json')))
 publishenv=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1');publishenv.pop('QAWM_DEVELOPMENT_LEASE_FD',None)
 child=subprocess.Popen(['python3','-u',str(publisher_path)],env=publishenv,cwd=str(S),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 result=dict(epoch=time.time(),publisher_pid=child.pid,active_family=pointer,selected_executor=executor,protocol=bind(F/'PROTOCOL.json'),
  completed_full_model_CPU_integration=bind(F/'FULL_MODEL_CPU_INTEGRATION.json'),migrated_unassigned_quantized_plans=migrated,
  native_qualification_parent_proof_phase=proof.get('phase'),native_qualification_lease_held_during_successful_proof_handoff=True if proof.get('phase')=='complete' else None,formal_SR=None)
 save(F/'START.json',result);print(json.dumps(result))
if __name__=='__main__':main()
