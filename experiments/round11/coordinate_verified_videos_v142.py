"""Versioned CPU-only rendering with the frozen actual camera order."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
F=Path(__file__).resolve().parent;S=F.parent
J=S/'jobs/M0-transport-contactgate-v142-development-H10'
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return None
def state(**value):
 value.update(pid=os.getpid(),epoch=time.time());p=F/'VIDEO_COORDINATOR_V129.json';t=p.with_suffix('.pending');t.write_text(json.dumps(value,indent=2));t.replace(p)
if __name__=='__main__':
 children={};deadline=time.time()+7*86400
 while time.time()<deadline:
  try:
   pending=[];ready=[]
   for seed in [2026112101,2026112102]:
    root=J/('seed'+str(seed));status=read(root/'status.json') or {}
    if status.get('success') is not True:
     pending.append(dict(seed=seed,phase=status.get('phase'),controls=status.get('executed_controls')));continue
    result=read(root/'visualization-v129/VIDEO_READY.json')
    if result:
     assert result['sensor_view_order']==['fixed_detail','wrist'] and result['renderer_version']==129
     ready.append(dict(seed=seed,receipt=str(root/'visualization-v129/VIDEO_READY.json')));continue
    if seed in children:
     child=children[seed]
     if child.poll() is not None:
      state(phase='renderer_requires_repair',seed=seed,exit_code=child.returncode,log=str(root/'video-render-v129.log'));sys.exit(2)
    else:
     env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
     children[seed]=subprocess.Popen([sys.executable,str(F/'render_model_visualization_v129.py'),'--episode',str(root)],env=env,stdout=(root/'video-render-v129.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    pending.append(dict(seed=seed,phase='rendering_actual_success',pid=children[seed].pid))
   state(phase='verified_success_video_ready' if ready else 'waiting_actual_success_or_encoding',ready=ready,pending=pending)
   if ready:break
  except Exception as error:state(phase='coordinator_requires_repair',error=repr(error),traceback=traceback.format_exc());break
  time.sleep(15)
