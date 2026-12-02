"""Read completed RGB/proprioception on CPU while actual A2 runs on the GPU."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
from inspect_native_public_progress import WORKER

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/native-v32-public-progress-v1'

def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import json,hashlib
D=Path(%r);trial=D.parent/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB';root=trial/'seed202610902'
status=json.loads((root/'status.json').read_text());assert status['executed_controls']==26 and status['phase']=='complete_diagnostic_attempt'
if D.exists():raise RuntimeError('Preserve existing current-RGB progress readout')
D.mkdir();frames=[]
for i in range(27):
 p=root/('public-observation-%%03d.pt'%%i);frames.append(dict(frame=i,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(D/'INPUTS.json').write_text(json.dumps(dict(trial=str(trial),completed_public_frames=frames,
 physical_diagnostics_loaded=False,optimizer_updates=0,executed_actions=0),indent=2))
print('prepared')
'''%D
  execute(c,'python3 -c '+shlex.quote(code),timeout=30)
  source=WORKER.replace('tracking(model);goal_plane(model);previous=None;rows=[]',
    'tracking(model);goal_plane(model)\n from support_consistent_rgb_geometry_v1 import install as support_RGB\n support_RGB(model);previous=None;rows=[]')
  anchor='estimated_object_position_m=x.object_position_m.tolist(),'
  assert source.count(anchor)==1
  source=source.replace(anchor,anchor+'estimated_object_velocity_m_s=x.object_velocity_m_s.tolist(),estimated_object_quaternion_wxyz=x.object_quaternion_wxyz.tolist(),',1)
  source=source.replace(" save(phase='complete',rows=rows,frames=len(rows),checkpoint_sha256=plan['checkpoint']['sha256'],",
   " from dataclasses import asdict\n torch.save(asdict(previous.detach()),ROOT/'final-public-belief.pt')\n save(phase='complete',rows=rows,frames=len(rows),checkpoint_sha256=plan['checkpoint']['sha256'],",1)
  compile(source,'read_current_RGB.py','exec')
  with s.open(D+'/read_current_RGB.py','w') as f:f.write(source)
  with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={'read_current_RGB.py':hashlib.sha256(source.encode()).hexdigest()}),indent=2))
  code=r'''from pathlib import Path
import subprocess,json,os
D=Path(%r);p=subprocess.Popen(['nice','-n','10',%r,'-u',str(D/'read_current_RGB.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 stdout=(D/'read.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(D,P+'/envs/isaac-glibc235/bin/python')
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
  (HERE/'NATIVE32_PUBLIC_PROGRESS_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()

if __name__=='__main__':main()
