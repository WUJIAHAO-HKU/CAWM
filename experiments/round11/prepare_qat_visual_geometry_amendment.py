"""Prepare matched QAT observation/scoring amendments without starting QAT.

The original source/owner remain unchanged until native integration is checked.
Both ordinary/contact recipes retain300 updates, both profiles and effectiveB4.
"""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=T+'/QAT/source-v3-visual-geometry-score'

def main():
    c=connection('10.103.9.37',50791);s=c.open_sftp()
    native=connection('219.223.181.7',25118);n=native.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,shutil
T=Path(%r);D=Path(%r)
status=T/'QAT/seed0/fit/status.json'
if status.exists():raise RuntimeError('Inspect actual QAT fit before preparing a new release')
if D.exists():
 assert not (T/'qat_owner_v7_visual_geometry_score.py').exists(),'Prepared owner already exists; do not rewrite its release'
 assert (D/'train_task_qat.py').read_bytes()==(T/'QAT/source-v2-capture/train_task_qat.py').read_bytes(),'Only the unmodified failed staging prefix may resume'
 (D/'PREPARATION_REPAIR.json').write_text(json.dumps(dict(reason='Initial preparation used a substring indentation count; the untouched trainer has three substrings but two exact two-space protocol writes',GPU_jobs_started=0,active_owner_changed=False),indent=2))
else:
 D.mkdir()
 for p in (T/'QAT/source-v2-capture').iterdir():
  if p.is_file():shutil.copy2(p,D/p.name)
print('prepared')
'''%(T,D)
        execute(c,'python3 -c '+shlex.quote(code))
        for name in ['visual_task_potential_v1.py','support_consistent_rgb_geometry_v1.py']:
            raw=(HERE/name).read_bytes();compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as f:f.write(raw)
        with n.open(R+'/intermediate-M0-H5-complete-native-v32-support-consistent-RGB/package/visual-task-formal-mppi.py','rb') as f:score=f.read()
        score_sha=hashlib.sha256(score).hexdigest()
        with s.open(D+'/planning_score.py','wb') as f:f.write(score)
        code=r'''from pathlib import Path
import hashlib,json
T=Path(%r);D=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=D/'train_task_qat.py';text=p.read_text()
anchor="  teacher=restore_full_model(payload,runtime_path=a.runtime,runtime_sha256=a.runtime_sha,device=device,backend='tensor').eval()"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n  from support_consistent_rgb_geometry_v1 import install as support_RGB\n  from visual_task_potential_v1 import install as task_potential\n  support_RGB(teacher);task_potential(teacher)",1)
anchor="   prepare_switchable(model,variant_id=payload['training_protocol'].get('variant_id','M0'))";assert text.count(anchor)==1
text=text.replace(anchor,anchor+'\n   support_RGB(model);task_potential(model)',1)
anchor="\n  atomic_json(out/'protocol.json',protocol)"
assert text.count(anchor)==2
amendment=dict(schema='qawm-matched-current-RGB-and-terminal-task-score-QAT-amendment-v1',
 observation='Same current-RGB known-support consistency filter for frozen teacher and both students; original visibility/stereo/3px limits retained',
 task_score='Discounted learned predicted reward plus explicit terminal predicted-geometry task potential, shared by teacher/student ranking and native MPPI',
 model_neural_source_or_float_training_changed=False,simulator_truth_inputs_or_supervision_added=False,
 target_optimizer_updates_per_recipe=300,effective_batch=4,profiles=['FP16','W8A8'],ordinary_and_contact_losses_retained=True,
 source_files={name:sha(D/name) for name in ['visual_task_potential_v1.py','support_consistent_rgb_geometry_v1.py','planning_score.py']})
text=text.replace(anchor,"\n  protocol['visual_geometry_and_task_score_amendment']="+repr(amendment)+anchor,1)
compile(text,str(p),'exec');p.write_text(text)
owner=(T/'qat_owner_v6_expanded_H10.py').read_text()
owner=owner.replace("ROOT/'QAT/source-v2-capture/train_task_qat.py'","ROOT/'QAT/source-v3-visual-geometry-score/train_task_qat.py'")
old="str(BASE/'formal-main-campaign-v1/formal_mppi.py')";new="str(ROOT/'QAT/source-v3-visual-geometry-score/planning_score.py')"
assert owner.count(old)==1;owner=owner.replace(old,new,1)
old="'0f00c0b028f300269385655a24db5ce0516df28f1ffe99ad03fe027a28afc683'"
assert owner.count(old)==1;owner=owner.replace(old,repr(sha(D/'planning_score.py')),1)
compile(owner,'qat_owner_v7_visual_geometry_score.py','exec');(T/'qat_owner_v7_visual_geometry_score.py').write_text(owner)
manifest=dict(schema='qawm-prospective-paired-QAT-visual-geometry-score-v3',
 files={p.name:sha(p) for p in D.iterdir() if p.is_file() and p.name!='source-manifest.json'},
 owner_source= dict(path=str(T/'qat_owner_v7_visual_geometry_score.py'),sha256=sha(T/'qat_owner_v7_visual_geometry_score.py')),
 amendment=amendment,actual_completed_M0_still_required=True,actual_native_integration_required_before_owner_replacement=True,
 old_QAT_source_and_owner_unchanged=True,formal_QAT_optimizer_updates=0,GPU_jobs_started=0)
(D/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(root=str(D),manifest_sha256=sha(D/'source-manifest.json'),owner=manifest['owner_source'],score_sha256=sha(D/'planning_score.py'),active_owner_replaced=False,formal_QAT_updates=0)))
'''%(T,D)
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
        assert result['score_sha256']==score_sha
        (HERE/'QAT_VISUAL_GEOMETRY_SCORE_V3_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
    finally:s.close();n.close();c.close();native.close()

if __name__=='__main__':main()
