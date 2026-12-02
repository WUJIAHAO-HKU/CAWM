"""CPU-only, same immutable data, explicit new CAD-clipped label source."""
import json,os,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def save(x):
 p=ROOT/'STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def main():
 deadline=time.monotonic()+2400
 save(dict(status='running',phase='waiting_CADclip_v5_labels_events',owner_pid=os.getpid(),old_zero_label_failure_preserved=True,started_epoch=time.time()))
 while time.monotonic()<deadline:
  if (ROOT/'LABELS_EVENTS_READY_V5.json').exists():
   try:
    from finalize_b2_cadclip_v5_ready import finalize
    ready=finalize(ROOT);save(dict(status='ready',phase='complete',ready_bindings_path=str(ROOT/'ready-bindings.json'),camera_condition_sha256=ready['camera_condition_sha256'],completed_epoch=time.time()));return
   except Exception as error:save(dict(status='needs_data',phase='CADclip_v5_gate_failed',error=repr(error),traceback=traceback.format_exc(),old_zero_label_failure_preserved=True));raise
  time.sleep(5)
 save(dict(status='needs_data',phase='CADclip_v5_label_deadline',deadline_seconds=2400));raise TimeoutError('CAD-clipped sidecar gate did not finish')
if __name__=='__main__':main()
