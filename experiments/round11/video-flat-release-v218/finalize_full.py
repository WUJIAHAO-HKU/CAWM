from pathlib import Path
import sys,json,time,subprocess,traceback,gzip,shutil,hashlib
D=Path(__file__).resolve().parent;name=sys.argv[1];C=D/name
O=Path('/root/blockdata/qawm-video-v218')/(name+'-videos')
try:
 while not (C/'RESULT.json').exists():
  if (C/'exception.txt').exists():raise RuntimeError((C/'exception.txt').read_text())
  time.sleep(5)
 r=json.loads((C/'RESULT.json').read_text());assert r['passed'],r
 assert json.loads((C/'DISCLOSURE.json').read_text())['full_task']
 subprocess.run([sys.executable,str(D/'audit_motion.py'),str(C)],check=True)
 subprocess.run([sys.executable,str(D/'opening_audit.py'),str(C)],check=True)
 opening=json.loads((C/'OPENING_AUDIT.json').read_text());assert opening['approximately_symmetric'],opening
 a=json.loads((C/'MOTION_AUDIT.json').read_text())
 assert a['max_tick_displacement_um']<5 and a['minimum_support_gap_um']>-.2
 assert a['minimum_true_needle_clearance_um']>-.1
 subprocess.run([sys.executable,str(D/'render_substeps.py'),str(C),str(O)],check=True)
 for f in ['RESULT.json','MOTION_AUDIT.json','OPENING_AUDIT.json','OPENING_CONTROL.json','DISCLOSURE.json','SCENE.json','ADHESION_PARAMETERS.json','FOLLOW_CHECK.json',
           'PLACEMENT_PLAN.json','script_snapshot.py','demo_bridge_snapshot.py','static_cache_snapshot.py']:
  shutil.copy2(C/f,O/f)
 for f in ['effective-physics.json','DEMO_SOLVER_OVERRIDE.json']:shutil.copy2(C/'native'/f,O/f)
 m=json.loads((O/'VIDEO_MANIFEST.json').read_text());m['records']=[]
 for f in ['physics_ticks.jsonl','timeline.jsonl','control_segments.jsonl']:
  dest=O/(f+'.gz')
  with (C/f).open('rb') as src,gzip.open(dest,'wb',compresslevel=5) as dst:shutil.copyfileobj(src,dst)
  m['records'].append(dict(name=dest.name,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
 m['original_RGB_directory']=str(C.resolve()/'frames')
 m['scene']='Original flat receiving platform; no slots or auxiliary fixture'
 m['evidence']='Scripted physics; illustrative history, contact probabilities, candidate hypotheses and precision budgets; not measured model outputs'
 (O/'VIDEO_MANIFEST.json').write_text(json.dumps(m,indent=2))
 link=D/(name+'-videos')
 if not link.exists():link.symlink_to(O,target_is_directory=True)
 (C/'DELIVERY_READY.json').write_text(json.dumps(dict(output=str(O))))
 print('DELIVERY_READY',O,flush=True)
except BaseException:
 (C/'FINALIZE_ERROR.txt').write_text(traceback.format_exc());raise
