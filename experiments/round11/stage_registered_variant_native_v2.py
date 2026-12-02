"""Instantiate the current complete native pipeline using actual A2-H5 weights.

CPU construction/current observation only; no partial-weight performance result
and no native GPU job is started. The same source also accepts actual completed
variant checkpoints, and explicitly rejects implicit M0/A2 substitutions.
"""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
from registered_variant_native_source_v2 import policy_source

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/registered-variant-native-factory-v2'

WORKER=r'''from pathlib import Path
import json,sys,os,time,traceback
D=Path(__file__).resolve().parent;plan=json.loads((D/'plan.json').read_text())
sys.path[:0]=[str(D/'package')]
import torch
torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
state=dict(phase='construct_actual_A2_native_policy_CPU',pid=os.getpid(),GPU_jobs_started=0,
 optimizer_updates=0,executed_actions=0,formal_Task2_SR=None)
def save(**values):
 state.update(values,epoch=time.time());p=D/'status.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'status.json')
save()
try:
 policy=DiagnosticPolicy(plan,device='cpu');policy.reset(202610902)
 observation=torch.load(D.parent/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902/public-observation-000.pt',map_location='cpu',weights_only=True)
 o=policy.PublicObservation.from_dict(observation,512)
 with torch.no_grad():belief=policy.model.observe(o,initial_velocity_is_known_zero=True)
 assert policy._registered_variant_inventory['variant']=='A2'
 assert policy._registered_variant_inventory['graph_class']=='PooledRelationMLP'
 assert policy.parameter_inventory['logical_parameters']==988136
 assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
 assert policy.model._support_consistent_RGB_installed and policy.model._visual_task_potential_installed
 save(phase='actual_A2_native_pipeline_constructed_with_current_RGB',inventory=policy._registered_variant_inventory,
  parameters=policy.parameter_inventory,geometry_valid=belief.geometry_valid.tolist(),velocity_valid=belief.velocity_valid.tolist(),
  support_geometry=policy._support_RGB_geometry['records'][-1:],checkpoint_lineage=policy.checkpoint_lineage,
  mode=policy.planner.mode,source_construction_is_not_task_evaluation=True)
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
'''

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,hashlib,os,shutil,torch
R=Path(%r);D=Path(%r);old=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
if D.exists():raise RuntimeError('Preserve existing actual variant native proof')
D.mkdir();shutil.copytree(old/'package',D/'package')
source=R/'variant-native-factory-v1/A2-H5/checkpoint.pt'
payload=torch.load(source,map_location='cpu',weights_only=True)
assert payload['training_protocol']['variant_id']=='A2'
assert payload['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
assert payload['training_protocol']['logical_parameters']==988136
os.link(source,D/'checkpoint.pt')
base=json.loads((old/'plan.json').read_text());oldreceipt=json.loads(Path(base['frozen_training_receipt']['path']).read_text())
flags={k:bool(payload['state_dict'][k]) for k in oldreceipt['global_qualification_flags']}
receipt=dict(scope='intermediate_named_variant_native_development',variant_id='A2',logical_parameters=988136,
 checkpoint_sha256=sha(D/'checkpoint.pt'),actual_phase_updates=payload['resume']['phase_updates'],
 world_optimizer_steps=int(payload['state_dict']['world_optimizer_steps']),global_qualification_flags=flags,training_complete=False,
 checkpoint_source=str(source),independent_A2_training_not_M0_tensor_substitution=True)
(D/'training-receipt.json').write_text(json.dumps(receipt,indent=2))
for name in ['TRAINING_PROTOCOL.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:
 shutil.copy2(old/name,D/name)
(D/'base-plan.json').write_text(json.dumps(base,indent=2));print('prepared')
'''%(R,D)
        execute(c,"env CUDA_VISIBLE_DEVICES='' "+P+'/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=60)
        with s.open(D+'/package/diagnostic_policy.py','rb') as f:original=f.read().decode()
        transformed=policy_source(original)
        with s.open(D+'/package/diagnostic_policy.py','w') as f:f.write(transformed)
        for name,raw in [('variant_inference_factory_v2.py',(HERE/'variant_inference_factory_v2.py').read_bytes()),('check_current_variant.py',WORKER.encode())]:
            compile(raw,name,'exec')
            target=D+'/package/'+name if name.startswith('variant_') else D+'/'+name
            with s.open(target,'wb') as f:f.write(raw)
        code=r'''from pathlib import Path
import json,hashlib
D=Path(%r);R=D.parent;pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','variant_inference_factory_v2.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((D/'base-plan.json').read_text());old=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB'
def relocated(value):
 if isinstance(value,dict):return {k:relocated(v) for k,v in value.items()}
 if isinstance(value,list):return [relocated(v) for v in value]
 if isinstance(value,str) and value.startswith(str(old)+'/'):return str(D)+value[len(str(old)):]
 return value
plan=relocated(plan)
plan.update(variant='A2',deployment_id='A2',prediction_mode='hybrid',allow_registered_H5_development=True,
 checkpoint=bind(D/'checkpoint.pt'),frozen_training_receipt=bind(D/'training-receipt.json'),
 diagnostic_execution_receipt=bind(pkg/'diagnostic_policy.py'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 ablation_helper=bind(R/'inference-transfer/formal-main-campaign-v1_ablation_variants.py'),
 execution_scope='Actual separately trained A2-H5 CPU construction/current-RGB proof only; no planning actions or formal result')
for name in ['package','development_source']:plan[name]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
save(D/'plan.json',plan);save(D/'SOURCE_CONSTRUCTION.json',dict(source_plan=bind(D/'plan.json'),
 real_A2_checkpoint=plan['checkpoint'],constructor=bind(pkg/'variant_inference_factory_v2.py'),GPU_jobs_started=0,formal_Task2_SR=None))
print('bound')
'''%D
        execute(c,'python3 -c '+shlex.quote(code),timeout=30)
        code="from pathlib import Path;import json,subprocess,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'check_current_variant.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=%r,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/'CPU-check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python',P+':'+P+'/Mini:'+P+'/src')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'REGISTERED_VARIANT_NATIVE_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
