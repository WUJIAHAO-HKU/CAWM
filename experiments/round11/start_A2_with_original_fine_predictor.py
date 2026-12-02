"""Retain failed A2 TRAIN calibration and use its original numerical solver.

No coarse resolution is admitted when the matched RGB batch is not ready.
That calibration failure is not used as an extra gate on a native observation.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/A2-H5-native-development-v1'

def main():
 c=connection('219.223.181.7',25118)
 try:
  code=r'''from pathlib import Path
import hashlib,json,subprocess,time
D=Path(%r);P='/opt/data/private/qawm_assembly';C=D/'numerical';pkg=D/'package'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
failure=json.loads((C/'status.json').read_text())
assert failure['phase']=='failed' and 'Fixed public causal history is not ready' in failure['error']
assert failure['optimizer_updates']==0 and failure['native_actions_executed']==0
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not (D/'OWNER.json').exists()
policy=pkg/'diagnostic_policy.py';text=policy.read_text();(D/'pre-calibration-native-policy.py').write_text(text)
old="        from adaptive_predictor_substep_candidate import install as adaptive_numerics\n        self._adaptive_integration=adaptive_numerics(self.model.physics,plan['numerical_development']['selected_coarse_substep_s'])"
assert text.count(old)==1
text=text.replace(old,"        self._adaptive_integration=dict(mode='original_fine_predictor',coarse_resolution_not_admitted=True,training_window_readiness_failure_retained=True)",1)
compile(text,str(policy),'exec');policy.write_text(text)
m=json.loads((pkg/'source-manifest.json').read_text());m['files'][policy.name]=sha(policy);save(pkg/'source-manifest.json',m)
plan=json.loads((D/'plan.json').read_text());plan['numerical_development']=dict(mode='original_unmodified_fine_predictor',
 calibration_status=dict(path=str(C/'status.json'),sha256=sha(C/'status.json')),coarse_resolution_admitted=False,
 failure=failure['error'],scope='Actual A2 H5 development. Failed TRAIN batch remains failed. Native observations retain their own unchanged validity checks.')
for k in ['package','development_source']:plan[k]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['diagnostic_execution_receipt']=dict(path=str(policy),sha256=sha(policy))
plan['execution_scope']='Actual separately trained A2 H5 native development using original fine physics; no task/controller/label fallback'
save(D/'plan.json',plan);save(D/'ORIGINAL_FINE_FALLBACK.json',dict(phase='original_A2_numerics_retained_after_RGB_calibration_failure',failure=failure,formal_SR=None,plan_sha256=sha(D/'plan.json')))
command='cd '+P+' && source scripts/local_runtime.sh && source scripts/activate_graphics.sh && export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}" && export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python" && exec "$QAWM_NATIVE_PYTHON" -u '+str(D/'run_H5_native_development_owner.py')
p=subprocess.Popen(['bash','-c',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),plan_sha256=sha(D/'plan.json'),calibration_failure_preserved=True,coarse_resolution_admitted=False,formal_SR=None)
save(D/'NATIVE_FINE_DEPLOY.json',v);print(json.dumps(v))
'''%D
  value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
  (HERE/'ACTUAL_A2_NATIVE_ORIGINAL_FINE_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
  print(json.dumps(value))
 finally:c.close()

if __name__=='__main__':main()
