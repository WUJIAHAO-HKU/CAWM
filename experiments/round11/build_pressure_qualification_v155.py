"""Generate a new frozen qualification runner; retain the failed v148 run."""
from pathlib import Path
import hashlib
import json

L = Path(__file__).resolve().parent
source = (L / 'qualify_pressure_contractions_v148.py').read_text(encoding='utf-8')
old = ''' while time.time()<deadline:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   if time.time()-last>30:save(phase='waiting_live_episode_exclusive_GPU');last=time.time()
   time.sleep(2);continue
  if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
   fcntl.flock(lease,fcntl.LOCK_UN);time.sleep(5);continue
  break
 else:raise TimeoutError('Bounded7h queue expired without stopping a task')'''
new = ''' save(phase='blocking_queue_after_current_trial',queue_deadline_epoch=deadline,
      does_not_interrupt_current_trial=True,NN_weights_frozen=True)
 fcntl.flock(lease,fcntl.LOCK_EX)
 cleanup_deadline=time.time()+90
 while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15).strip():
  if time.time()>cleanup_deadline:raise TimeoutError('GPU still occupied after exclusive lease acquisition')
  time.sleep(2)'''
assert source.count(old) == 1
source = source.replace(old, new, 1)
assert source.count('from fused_pressure_contractions_v148 import install') == 1
source = source.replace('from fused_pressure_contractions_v148 import install',
                        'from fused_pressure_contractions_v155 import install', 1)
compile(source, '<qualification-v155>', 'exec')
(L / 'qualify_pressure_contractions_v155.py').write_text(source, encoding='utf-8')
(L / 'PRESSURE_QUALIFICATION_RUNNER_LINEAGE_V155.json').write_text(json.dumps(dict(
    parent_sha256=hashlib.sha256((L / 'qualify_pressure_contractions_v148.py').read_bytes()).hexdigest(),
    runner_sha256=hashlib.sha256(source.encode()).hexdigest(),
    changes=['Independent compiler namespaces', 'Blocking lease queued after the current trial'],
    numerical_matrix_and_tolerances_changed=False), indent=2), encoding='utf-8')
