"""Freeze a separate user-requested selective-integration evaluation package."""
from pathlib import Path
import hashlib,json,shutil,sys,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'selective-formal-v211';OLD=S/'package-runtime-cache-v205';P=S/'package-selective-runtime-v211'
J0=S/'jobs/M0-frozen-current-v205-final_test-H10';J=S/'jobs/M0-frozen-current-v211-final_test-H10'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json') if p.is_dir() else sha(p))
def immutable(p,v):
 if p.exists():assert read(p)==v,str(p)
 else:p.write_text(json.dumps(v,indent=2)+'\n')

def main():
 if (D/'PREPARED.json').exists():print(json.dumps(read(D/'PREPARED.json')));return
 assert sys.version_info>=(3,9)
 assert sha(OLD/'source-manifest.json')=='b4032a695433b45025a1bb1e972d8ea97f241e50a1d7cad709d21199dfcfd55e'
 regression=read(D/'GPU_INDEPENDENT_SELECTIVE_COMPARISON_R10.json')
 assert len(regression['rows'])==5
 assert all(r['feasible_identical'] and all(f['passed'] for f in r['fields'].values()) for r in regression['rows'])
 # The original aggregate diagnostic gate failed and remains recorded. User
 # now explicitly requests this implementation as a separate formal runtime.
 assert regression['all_passed'] is False
 analysis=read(D/'VALID_OUTPUT_ANALYSIS_R10.json')
 assert analysis['all_five_state_field_comparisons_passed'] and analysis['all_feasibility_flags_identical']
 differences=read(D/'REJECTED_IMPULSE_DIFFERENCES_R10.json')
 assert all(not any(r['row_validity']) for r in differences)
 assert not P.exists() and not J.exists(),'Keep earlier preparations immutable'
 contract=dict(schema='qawm-user-selective-deployment-v211',epoch=time.time(),
  user_instruction='那把按需精算接入正式评测，然后启动评测',
  architecture_changed=False,parameters=1098888,optimizer_updates=0,training_and_QAT_paused=True,
  coarse_substep_s=.002,fine_substep_s=.0005,search_candidates=16,
  physical_integration='Coarse full batch; fine solve only coarse-failed rows. Keep original NN and geometry batch shapes. Fall back to complete fine batch if contact-step regime changes.',
  primary_state_and_feasibility_regression=bind(D/'GPU_INDEPENDENT_SELECTIVE_COMPARISON_R10.json'),
  original_aggregate_diagnostic_gate_passed=False,
  discrepancy='One already-rejected candidate control-impulse aggregate differs by9.830706737480772e-17Ns. No rejected flag is promoted; raw discrepancy retained.',
  claim='User-authorized measured selective-runtime study; not bitwise equivalence or established speedup.',
  success_rule_changed=False,raw_failures_retained=True,no_test_outcome_based_checkpoint_selection=True,
  cohort='Same preregistered32 resets and frozen520 weights. First reset has earlier incomplete attempts; report separate runtime results and the user-requested switch. Do not call it32 wholly unused resets.')
 immutable(D/'DEPLOYMENT_CONTRACT.json',contract)
 shutil.copytree(OLD,P,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copy2(D/'selective_refinement_v211.py',P/'selective_refinement_v211.py')
 text=(OLD/'diagnostic_policy.py').read_text()
 text+='''

_BeforeSelectiveRuntimeV211=DiagnosticPolicy
class DiagnosticPolicy(_BeforeSelectiveRuntimeV211):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        import torch
        from selective_refinement_v211 import install as selective
        with torch.no_grad():
            stats=selective(self.model.physics,plan['numerical_development']['selected_coarse_substep_s'])
        self._runtime_cache_v205['selective_fine_enabled']=True
        self._selective_runtime_v211=dict(enabled=True,implementation_sha256=stats['source_sha256'],
            schema=stats['schema'],keeps_full_architecture=True,original_aggregate_diagnostic_gate_passed=False)
        self._adaptive_integration=dict(near_substep_s=plan['numerical_development']['selected_coarse_substep_s'],
            adaptive_integration=stats,scope='User-enabled failed-row fine integration; raw diagnostics retained')
        original_act=self.act
        def act(observation):
            action,record=original_act(observation)
            record['selective_refinement_runtime']=dict(self._selective_runtime_v211)
            return action,record
        self.act=act
'''
 compile(text,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(text)
 manifest=read(OLD/'source-manifest.json');manifest['files']={n:sha(P/n) for n in manifest['files']}
 manifest['files']['selective_refinement_v211.py']=sha(P/'selective_refinement_v211.py')
 manifest['selective_runtime_v211']=dict(parent=bind(OLD),selective_fine_enabled=True,
  deployment_contract=bind(D/'DEPLOYMENT_CONTRACT.json'),architecture_or_weights_changed=False,
  rejected_only_impulse_difference_preserved=True,original_aggregate_diagnostic_gate_passed=False,
  full_NN_and_geometry_batch_shapes_preserved=True,old_position_SQP_and_all_constraints_preserved=True,
  cached_selector_metadata_retained=True,already_accepted_coarse_rows_retained=True)
 (P/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 J.mkdir()
 for name in ['checkpoint.pt','training-receipt.json']:shutil.copy2(J0/name,J/name)
 def relocate(x):
  if isinstance(x,list):return [relocate(v) for v in x]
  if isinstance(x,dict):
   r={k:relocate(v) for k,v in x.items()}
   if isinstance(r.get('path'),str) and 'sha256' in r and r['path'].startswith((str(P),str(J))):return bind(Path(r['path']))
   return r
  if isinstance(x,str):return x.replace(str(OLD),str(P)).replace(str(J0),str(J))
  return x
 plan=relocate(read(J0/'plan.json'));plan['deployment_id']=J.name
 plan['runtime_optimization_v205']['selective_fine_enabled']=True
 plan['runtime_optimization_v205']['scientific_condition']='Parent cache package retained; now user explicitly enables selective fine integration under separate v211 runtime and records.'
 plan['selective_refinement_v211']=dict(enabled=True,implementation=bind(P/'selective_refinement_v211.py'),
  deployment_contract=bind(D/'DEPLOYMENT_CONTRACT.json'),original_aggregate_diagnostic_gate_passed=False)
 plan['execution_scope']='Frozen520 full M0 on preregistered32 resets with user-enabled selective fine integration; earlier incomplete first-reset attempts disclosed'
 immutable(J/'plan.json',plan)
 sys.path.insert(0,str(P));from diagnostic_policy import diagnostic_execution_receipt,verify_source
 verify_source(bind(P));admission=diagnostic_execution_receipt(plan)
 assert sha(J/'checkpoint.pt')=='e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8'
 immutable(J/'BOUND_CHECKPOINT.json',dict(checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],source=bind(P),readiness=admission))
 result=dict(phase='selective_package_prepared',package=bind(P),job=str(J),plan=bind(J/'plan.json'),
  checkpoint=plan['checkpoint'],selective_fine_enabled=True,training_resumed=False,SDK_started=False)
 immutable(D/'PREPARED.json',result);print(json.dumps(result))

if __name__=='__main__':main()
