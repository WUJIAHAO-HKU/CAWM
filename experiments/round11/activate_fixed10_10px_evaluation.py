from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
OLD='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
NEW=OLD.replace('-v1','-v2-reprojection10px')
proof=json.loads((H/'FIXED10_10PX_M0-H1-U10_RGB_AUDIT.json').read_text(encoding='utf-8'))
assert len(proof['rows'])==2 and all(all(r['geometry_valid'][0]) and all(r['velocity_valid'][0]) for r in proof['rows'])
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'fixed10_native_evaluation_owner.py'),NEW+'/fixed10_native_evaluation_owner.py')
 code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
old=Path(__OLD__);D=Path(__NEW__);P=Path('/opt/data/private/qawm_assembly')
assert not (D/'EVALUATION_DEPLOY.json').exists()
state=json.loads((old/'EVALUATION_STATUS.json').read_text())
assert state['phase'].startswith('waiting_'),state['phase']
q=Path('/proc')/str(state['pid'])/'cmdline'
if q.exists() and str(old/'fixed10_native_evaluation_owner.py').encode() in q.read_bytes().split(bytes([0])):os.kill(state['pid'],signal.SIGTERM)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),geometry_acceptance_px=10.,old_owner=state['pid'],
 same_actual_checkpoint_full_model_first_frame_acceptance='2/2 public-frame CPU replays; task SR not yet measured',
 depth_parallax_conditioning_finiteness_and_full_physical_solver_retained=True,
 training_uninterrupted=True,old3px_results_preserved=str(old),epoch=time.time())
(D/'EVALUATION_DEPLOY.json').write_text(json.dumps(v,indent=2))
doc=P/'Mini/doc/reprojection10px_deployment_20261102.json';doc.write_text(json.dumps(v,indent=2))
with (P/'Mini/doc/past_experiment.md').open('a') as f:
 f.write('\n\n### 2026-11-02: User authorizes10px execution-time stereo acceptance\n\n'
  'The prior3px early-development Task2 attempts stopped before the first action. '
  'A new common10px inference profile is frozen for M0/A1/A2/A3, with unchanged10 TRAIN episodes, model weights, neural architecture, H5/K16/I1 search and task endpoint. '
  'Training continues under its existing recipe. The original pixel-coordinate solver is retained; validity is recomputed using the explicit tolerance, not forced true. '
  'Positive-depth, parallax, conditioning, finite-value, visibility, CAD and physical-solver checks remain. '
  'On the same two recorded M0 development initial frames, geometry and initial velocity acceptance improved from0/2 to2/2. '
  'The coordinate outputs are exactly unchanged between3px and10px; synthetic nonfinite/negative-depth geometry remains rejected. '
  'A2 passes one of two recorded initial frames; the other remains below the unchanged learned-visibility threshold. '
  'These are observation replay results, not complete-task successes or measured localization accuracy. '
  'The10px SDK closed-loop owner has been launched; all3px failures remain under '+str(old)+'. '
  'Final32-reset outcomes have not been observed, and the new profile is common to every method.\n')
print(json.dumps(v))
'''.replace('__OLD__',repr(OLD)).replace('__NEW__',repr(NEW))
 compile(code,'activate-common10px.py','exec')
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=25));(H/'FIXED10_10PX_EVALUATION_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
# Move future exports and status reads to the new version; preserve old results.
for name in ['relay_fixed10_trained_checkpoints.py','fixed10_status.py','fixed10_native_live.py']:
 p=H/name;text=p.read_text(encoding='utf-8');assert OLD in text;p.write_text(text.replace(OLD,NEW),encoding='utf-8')
old_results=H/'FIXED10_ACTUAL_PAIRED_RESULTS.json'
if old_results.exists():
 import shutil
 shutil.copy2(old_results,H/'FIXED10_3PX_ACTUAL_PAIRED_RESULTS.json')
