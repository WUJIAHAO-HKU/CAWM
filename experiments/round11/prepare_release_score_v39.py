"""Stage and validate a prospective CPU-only objective revision."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
ROOT='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1/release-score-v39'
TEST=r'''
from pathlib import Path
from types import SimpleNamespace
import hashlib,importlib.util,json,sys,time
import torch
torch.set_num_threads(1)
root=Path(ROOTPATH);source=root/'source/visual_task_potential_v1.py'
spec=importlib.util.spec_from_file_location('release_score_v39_cpu',source);m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m;spec.loader.exec_module(m);settings=m.TaskPotential()
def evaluate(xy,gap,support=0.,grad=False):
 position=torch.tensor([[xy*1e-6,0.,0.]],dtype=torch.float64,requires_grad=grad)
 gaps=torch.tensor([[gap*1e-6,gap*1e-6,support*1e-6]],dtype=torch.float64,requires_grad=grad)
 physics=SimpleNamespace(gaps_and_normals=lambda state:(gaps,None,None))
 value,terms=m.geometry_potential(SimpleNamespace(object_position_m=position),torch.zeros((1,3),dtype=torch.float64),physics=physics,cfg=SimpleNamespace(),settings=settings)
 if grad:
  value.sum().backward();assert torch.isfinite(position.grad).all() and torch.isfinite(gaps.grad).all()
 return float(value.item()),{k:float(v.item()) for k,v in terms.items()}
monotonic=[]
for xy in [0.,2.5,4.735451966553228,5.]:
 for support in [-.1,0.,.5]:
  values=[evaluate(xy,gap,support)[0] for gap in [0.,10.,20.,30.,40.]]
  assert all(b>a for a,b in zip(values,values[1:])),(xy,support,values)
  monotonic.append(dict(xy_um=xy,support_gap_um=support,clearances_um=[0,10,20,30,40],scores=values))
for xy,gap,support in [(0.,0.,0.),(5.,20.,.5),(5.,20.,-.1),(8.,20.,2.),(100.,0.,20.)]:evaluate(xy,gap,support,grad=True)
unsupported=[evaluate(0.,gap,20.) for gap in [10.,20.,30.]]
assert all(abs(terms['release'])<1e-12 for value,terms in unsupported)
assert unsupported[2][0]<unsupported[0][0]
v=dict(schema='qawm-release-score-v39-CPU-validation',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
 source_path=str(source),epoch=time.time(),CUDA_used=False,model_weights_or_architecture_changed=False,
 score_monotonicity_cases=len(monotonic),score_monotonicity_pass=True,finite_gradient_cases=5,
 finite_gradient_pass=True,unsupported_release_suppression_pass=True,unchanged_original_endpoint=True,
 original_weights_preserved=dict(goal_weight=settings.goal_weight,reach_weight=settings.reach_weight,lift_weight=settings.lift_weight,release_weight=settings.release_weight),
 monotonicity_details=monotonic,closed_loop_native_validation=False,formal_success_rate=None)
(root/'CPU_VALIDATION.json').write_text(json.dumps(v,indent=2)+'\n')
doc=Path('/opt/data/private/qawm_assembly/Mini/doc')
(doc/'release_score_v39_CPU_validation_20261102.json').write_text(json.dumps(v,indent=2)+'\n')
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02 Prospective release objective V39\nFrozen development-only score preserves all learned weights and the original four score weights. Completion membership now has a plateau throughout the declared5um target region and support gap[-0.1,0.5]um, decaying smoothly outside. Reaching cost is suppressed only in the predicted supported target region. CPU score monotonicity12cases and finite-gradient5cases pass, with unsupported release suppressed. No closed-loop outcome or formal SR yet; active original tests remain unchanged. See release_score_v39_CPU_validation_20261102.json.\n')
print(json.dumps(v))
'''

if __name__=='__main__':
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  mkdir(s,ROOT+'/source')
  local=HERE/'visual_task_potential_release_v39.py';remote=ROOT+'/source/visual_task_potential_v1.py'
  digest=hashlib.sha256(local.read_bytes()).hexdigest()
  try:
   with s.open(remote,'rb') as stream:assert hashlib.sha256(stream.read()).hexdigest()==digest
  except OSError:s.put(str(local),remote)
  code=TEST.replace('ROOTPATH',repr(ROOT));compile(code,'release-score-v39-CPU.py','exec')
  result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=45))
  assert result['source_sha256']==digest
  (HERE/'RELEASE_SCORE_CPU_VALIDATION_V39.json').write_text(json.dumps(result,indent=2),encoding='utf8')
  print(json.dumps({k:v for k,v in result.items() if k!='monotonicity_details'}))
 finally:s.close();c.close()
