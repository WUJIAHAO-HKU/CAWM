"""Atomically bind a new inference package without editing the active A2 run."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/M0-H5-contact-consistent-native-v1'

def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);Q=R/'M0-H5-feasibility-restart-native-v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
proof=json.loads((Q/'STATIC_RESIDUAL_CACHE_CPU.json').read_text())
assert proof['phase']=='actual_full_H1_tensor_equality_passed' and proof['all_tensor_fields_equal']
assert proof['cache_statistics']['source_sha256']==sha(Q/'inference_static_residual_cache_candidate.py')
owner=json.loads((D/'COORDINATOR.json').read_text());assert owner['phase']=='await_actual_A2_native_exit'
args=Path('/proc',str(owner['pid']),'cmdline').read_bytes().split(b'\0');assert str(D/'coordinate_bounded_restart_trial.py').encode() in args
old=D/'package';new=D/'package-static-context-cache-v2';assert not new.exists();shutil.copytree(old,new)
shutil.copy2(Q/'inference_static_residual_cache_candidate.py',new/'inference_static_residual_cache_candidate.py')
shutil.copy2(Q/'STATIC_RESIDUAL_CACHE_CPU.json',D/'STATIC_RESIDUAL_CACHE_CPU_PROOF.json')
p=new/'diagnostic_policy.py';text=p.read_text()
anchor='        install_first_check(self,self._reference_physics,plan[\'executor_agreement_receipt\'])';assert text.count(anchor)==1
text=text.replace(anchor,"        from inference_static_residual_cache_candidate import install as reuse_static_residual\n        self._static_residual_cache=reuse_static_residual(self.model,reference_physics=self._reference_physics)\n"+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
text=text.replace(anchor,"        record['static_residual_context_cache']=dict(self._static_residual_cache)\n"+anchor,1)
compile(text,str(p),'exec');p.write_text(text)
manifest=json.loads((new/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','inference_static_residual_cache_candidate.py']:manifest['files'][name]=sha(new/name)
(new/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
replay=D/'replay_terminal_MPPI_restart.py';text=replay.read_text()
assert text.count("sys.path.insert(0,str(D/'package'))")==1
text=text.replace("sys.path.insert(0,str(D/'package'))","sys.path.insert(0,plan['package']['path'])",1)
compile(text,str(replay),'exec');temporary=replay.with_suffix('.pending');temporary.write_text(text);temporary.replace(replay)
before=json.loads((D/'plan.json').read_text());(D/'plan-before-static-cache-v2.json').write_text(json.dumps(before,indent=2))
def moved(v):
 if isinstance(v,dict):return {k:moved(x) for k,x in v.items()}
 if isinstance(v,list):return [moved(x) for x in v]
 if isinstance(v,str) and v.startswith(str(old)+'/'):return str(new)+v[len(str(old)):]
 return v
plan=moved(before)
for key in ['package','development_source']:plan[key]=dict(path=str(new),sha256=sha(new/'source-manifest.json'))
plan['diagnostic_execution_receipt']=dict(path=str(p),sha256=sha(p))
plan['static_residual_context_cache']=dict(source=dict(path=str(new/'inference_static_residual_cache_candidate.py'),sha256=sha(new/'inference_static_residual_cache_candidate.py')),
 CPU_proof=dict(path=str(D/'STATIC_RESIDUAL_CACHE_CPU_PROOF.json'),sha256=sha(D/'STATIC_RESIDUAL_CACHE_CPU_PROOF.json')),
 inference_only=True,training_and_autograd_unchanged=True,FP32_standard_head_only=True,
 dynamic_load_adapter_retained_every_microstep=True,reference_solver_uncached=True,
 complete_native_GPU_reference_agreement_required_before_first_action=True,measured_GPU_speedup_not_yet_established=True)
tmp=D/'plan.pending';tmp.write_text(json.dumps(plan,indent=2)+'\n');tmp.replace(D/'plan.json')
result=dict(phase='queued_native_inference_package_atomically_rebound',root=str(D),plan_sha256=sha(D/'plan.json'),
 package_source_manifest_sha256=sha(new/'source-manifest.json'),neural_model_or_training_modified=False,
 actual_CPU_H1_all_tensor_fields_equal=True,GPU_speed_claimed=False,actual_native_A2_unchanged=True)
(D/'STATIC_CONTEXT_CACHE_ACTIVATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%(R,D)
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
  (HERE/'STATIC_CONTEXT_CACHE_QUEUED_NATIVE_ACTIVATION.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()

if __name__=='__main__':main()
