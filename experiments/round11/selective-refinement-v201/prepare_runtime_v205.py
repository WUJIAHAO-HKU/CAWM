"""Prepare the qualified exact optimizations; do not activate or start trials.

Selective subgroup integration stays disabled after its failed intermediate
comparison. All frozen sources, checkpoints and the interrupted trial remain.
"""
from pathlib import Path
import hashlib,json,shutil
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'runtime-cache-v205';OLD=S/'package-frozen-current-v199';P=S/'package-runtime-cache-v205'
J0=S/'jobs/M0-frozen-current-v199-final_test-H10';J=S/'jobs/M0-frozen-current-v205-final_test-H10'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json') if p.is_dir() else sha(p))
def save(p,v):
 assert not p.exists(),str(p)
 p.write_text(json.dumps(v,indent=2)+'\n')

def main():
 if (D/'PREPARED.json').exists():print(json.dumps(read(D/'PREPARED.json')));return
 assert read(D/'GPU_ROWWISE_CACHED_COMPARISON_R5.json')['all_passed']
 assert read(D/'rowwise-COMPARISON-v203.json')['all_passed']
 assert sha(OLD/'source-manifest.json')=='6e5787d847a08b7a3105c11c975bc4f744076e6b720dcd89ed4152f38a83d14e'
 assert not P.exists() and not J.exists(),'Preserve earlier package preparation'
 shutil.copytree(OLD,P,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 helpers=['position_cache.py','position_rowwise.py','selector_metadata.py','adaptive_cached.py']
 for name in helpers:shutil.copy2(D/name,P/name)
 shutil.copy2(D/'native_output_io_v204.py',P/'native_output_io.py')
 text=(OLD/'diagnostic_policy.py').read_text()
 text+='''

# Execution-only qualified optimization. Keep the complete inherited policy,
# all learned modules, physical constraints, search budget and success rule.
_FrozenPolicyBeforeRuntimeCacheV205=DiagnosticPolicy
class DiagnosticPolicy(_FrozenPolicyBeforeRuntimeCacheV205):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        import torch
        from position_rowwise import install as rowwise_QP
        from adaptive_cached import install as cached_adaptive
        with torch.no_grad():
            self._runtime_cache_v205=dict(position=rowwise_QP(self.model.physics),
                adaptive=cached_adaptive(self.model.physics,plan['numerical_development']['selected_coarse_substep_s']),
                selective_fine_enabled=False)
        self._adaptive_integration=dict(near_substep_s=plan['numerical_development']['selected_coarse_substep_s'],
            adaptive_integration=self._runtime_cache_v205['adaptive'],
            scope='Exact cached whole-batch fallback; selective subgroup adapter not admitted')
'''
 compile(text,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(text)
 manifest=read(OLD/'source-manifest.json');manifest['files']={n:sha(P/n) for n in manifest['files']}
 manifest['files'].update({n:sha(P/n) for n in helpers})
 manifest['runtime_cache_v205']=dict(parent=bind(OLD),architecture_changed=False,weights_changed=False,
   solver_iterations_or_constraints_changed=False,selective_fine_enabled=False,
   cache_physics_proof=bind(D/'GPU_ROWWISE_CACHED_COMPARISON_R5.json'),
   rowwise_native_MPPI_proof=bind(D/'rowwise-COMPARISON-v203.json'),
   exact_optimizations=['rowwise certified QP termination','cached combinatorial constants','fused scalar conjunctions','cached numerical selectors','batched selector diagnostics','single host feasibility copy'],
   storage_repair='Keep verification-stat EIO inside existing bounded rename retry; never infer result completion without exact SHA')
 (P/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 J.mkdir()
 for name in ['checkpoint.pt','training-receipt.json']:shutil.copy2(J0/name,J/name)
 old_plan=read(J0/'plan.json')
 def relocate(x):
  if isinstance(x,list):return [relocate(v) for v in x]
  if isinstance(x,dict):
   r={k:relocate(v) for k,v in x.items()}
   if isinstance(r.get('path'),str) and 'sha256' in r and r['path'].startswith((str(P),str(J))):return bind(Path(r['path']))
   return r
  if isinstance(x,str):return x.replace(str(OLD),str(P)).replace(str(J0),str(J))
  return x
 plan=relocate(old_plan);plan['deployment_id']=J.name
 plan['runtime_optimization_v205']=dict(source=bind(P),selective_fine_enabled=False,
   original_plan=bind(J0/'plan.json'),training_resumed=False,weights_changed=False,
   interrupted_attempt=bind(J0/'ENGINEERING_REPAIR_REQUIRED.json'),
   scientific_condition='Same520 frozen weights and preregistered32 resets. Original seed4601 attempt retained as technical I/O interruption, no terminal SR. Exact execution/metadata repair only.')
 save(J/'plan.json',plan)
 sys=__import__('sys');sys.path.insert(0,str(P))
 from diagnostic_policy import diagnostic_execution_receipt,verify_source
 verify_source(bind(P));admission=diagnostic_execution_receipt(plan)
 save(J/'BOUND_CHECKPOINT.json',dict(checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],source=bind(P),readiness=admission))
 result=dict(phase='prepared_not_activated',package=bind(P),job=str(J),plan=bind(J/'plan.json'),
   original_attempt_preserved=True,selective_fine_enabled=False,training_updates=0,SDK_started=False)
 save(D/'PREPARED.json',result);print(json.dumps(result))

if __name__=='__main__':main()
