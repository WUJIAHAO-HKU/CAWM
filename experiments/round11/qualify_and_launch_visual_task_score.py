"""Check score units on public state, then replace an owned retreating pilot.

The unfinished development prefix is retained as interrupted, never counted as
a completed task result. No formal test, float training or QAT source changes.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v31-visual-task-score'

CHECK=r'''from pathlib import Path
import hashlib,json,sys
D=Path(%r);plan=json.loads((D/'plan.json').read_text())
sys.path[:0]=[str(D/'package'),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(1)
from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from temporal_rgb_keypoint_candidate import install as tracking
from pixel_likelihood_goal_plane_candidate import install as goal_plane
from visual_task_potential_v1 import geometry_potential,TaskPotential,install
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
path=Path(plan['checkpoint']['path']);assert sha(path)==plan['checkpoint']['sha256']
payload=torch.load(path,map_location='cpu',weights_only=True)
model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
tracking(model);goal_plane(model)
p=D.parent/'intermediate-M0-H5-complete-native-v30-contact-reference-QA/seed202610902/public-observation-000.pt'
o=PublicObservation.from_dict(torch.load(p,map_location='cpu',weights_only=True),512)
with torch.no_grad():belief=model.observe(o,initial_velocity_is_known_zero=True)
assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
before={n:x.detach().clone() for n,x in model.named_parameters()};physics=model.physics;receipt=install(model)
assert model.physics is physics and sum(p.numel() for p in model.parameters())==1098888
assert all(torch.equal(before[n],x) for n,x in model.named_parameters())
rows={};cfg=TaskPotential()
for name,action in [('stationary',[0,0,0,0,0]),('approach',[0,0,-1,0,0]),('retreat',[0,0,1,0,0]),('close',[0,0,0,0,-1]),('open',[0,0,0,0,1])]:
 a=torch.tensor([action],dtype=torch.float32,requires_grad=True)
 state=model.physics.actuator_step(belief.physical,a)
 potential,terms=geometry_potential(state,belief.goal_position_m,physics=model.physics,cfg=model.cfg,settings=cfg)
 grad,=torch.autograd.grad(potential.sum(),a)
 assert bool(torch.isfinite(potential).all() and torch.isfinite(grad).all())
 rows[name]=dict(terminal_potential=float(potential[0]),terms={k:v.detach().tolist() for k,v in terms.items()},action_gradient=grad.detach().tolist())
assert rows['approach']['terminal_potential']>rows['stationary']['terminal_potential']>rows['retreat']['terminal_potential']
assert rows['close']['terminal_potential']>rows['open']['terminal_potential']
value=dict(phase='public_state_task_score_units_checked',actual_full_parameters=1098888,checkpoint_sha256=plan['checkpoint']['sha256'],
 source=plan['visual_task_potential']['source'],score_settings=receipt,synthetic_actuator_geometry_counterfactuals=rows,
 optimizer_updates=0,executed_actions=0,GPU_used=False,physical_solver_or_learned_weights_changed=False,
 task_outcome_or_prediction_accuracy_claimed=False,private_simulator_state_loaded=False)
(D/'TASK_SCORE_UNIT_CHECK.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''

OWNER=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
D=Path(__file__).resolve().parent;old=D.parent/'intermediate-M0-H5-complete-native-v30-contact-reference-QA'
state=dict(phase='verify_owned_retreating_development_trial',pid=os.getpid(),formal_SR=None)
def save(**values):
 state.update(values,epoch=time.time());p=D/'TASK_SCORE_HANDOFF.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'TASK_SCORE_HANDOFF.json')
def args(pid):
 try:return [v.decode() for v in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0') if v]
 except FileNotFoundError:return []
save()
oldowner=json.loads((old/'OWNER.json').read_text());pid=int(oldowner['worker_pid']);ownerpid=int(oldowner['pid'])
expected=str(old/'package/run_diagnostic_native.py');actual=args(pid)
if not actual or expected not in actual:raise RuntimeError('Expected owned native worker is no longer current; inspect terminal outcome')
assert str(old/'run_H5_native_development_owner.py') in args(ownerpid)
current=json.loads((old/'seed202610902/status.json').read_text());assert current['executed_controls']>=24
before=dict(phase='controlled_development_resource_cutoff',reason='Public RGB/proprioception replay shows tool retreat88to219um with nearly stationary object; compare prospective explicit task score rather than spend the remaining300-control budget on this inspected development prefix',
 worker_pid=pid,worker_argv=actual,owner_pid=ownerpid,original_status=current,full300_control_endpoint_not_observed=True,
 counted_as_formal_trial=False,success_claimed=False,original_files_preserved=True,epoch=time.time())
(old/'DEVELOPMENT_TASK_SCORE_RESOURCE_CUTOFF.json').write_text(json.dumps(before,indent=2))
os.kill(pid,signal.SIGINT);save(phase='awaiting_owned_native_teardown',stopped_worker_pid=pid)
deadline=time.time()+180
while time.time()<deadline and (args(pid) or args(ownerpid)):time.sleep(2)
if args(pid) or args(ownerpid):raise RuntimeError('Owned interrupted pilot has not exited; no new SDK worker launched')
save(phase='old_owned_worker_and_owner_exited',original_prefix_retained=True)
launch='\n'.join(['cd /opt/data/private/qawm_assembly','source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="/opt/data/private/qawm_assembly/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
 'export PYTHONPATH="'+str(D/'package')+':/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
 'export QAWM_NATIVE_PYTHON="/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python"',
 'exec "$QAWM_NATIVE_PYTHON" -u '+str(D/'run_H5_native_development_owner.py')])
child=subprocess.Popen(['bash','-c',launch],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if child.poll() is not None:raise RuntimeError('Task score native owner exited at launch')
save(phase='prospective_visual_task_score_native_owner_started',new_owner_pid=child.pid,
 current_float_training_or_QAT_source_changed=False,full_architecture=True,formal_SR=None)
'''

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        py=P+'/envs/isaac-glibc235/bin/python'
        code=CHECK%D
        result=json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' "+py+' -c '+shlex.quote(code),timeout=90))
        print(json.dumps({k:v for k,v in result.items() if k!='synthetic_actuator_geometry_counterfactuals'}))
        with s.open(D+'/launch_task_score_after_owned_teardown.py','w') as f:f.write(OWNER)
        code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen(['python3','-u',str(D/'launch_task_score_after_owned_teardown.py')],stdout=(D/'handoff.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'HANDOFF_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%D
        deployment=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'VISUAL_TASK_POTENTIAL_NATIVE_HANDOFF_DEPLOY.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
        print(json.dumps(deployment))
    finally:s.close();c.close()

if __name__=='__main__':main()
