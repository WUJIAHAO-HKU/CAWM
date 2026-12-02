from pathlib import Path
import json,time,sys,subprocess,traceback
D=Path(__file__).resolve().parent;C=D/sys.argv[1]
try:
 while not (C/'RESULT.json').exists():
  if (C/'exception.txt').exists():raise RuntimeError((C/'exception.txt').read_text())
  time.sleep(5)
 r=json.loads((C/'RESULT.json').read_text());assert r['passed'],r
 subprocess.run([sys.executable,str(D/'audit_motion.py'),str(C)],check=True)
 a=json.loads((C/'MOTION_AUDIT.json').read_text())
 assert a['max_tick_displacement_um']<5 and a['minimum_support_gap_um']>-.2
 assert a['minimum_true_needle_clearance_um']>-.1
 subprocess.run([sys.executable,str(D/'render_plain.py'),str(C)],check=True)
except BaseException:
 (C/'SHORT_FINALIZE_ERROR.txt').write_text(traceback.format_exc());raise
