from pathlib import Path
import gzip,shutil,json,hashlib,sys
D=Path(__file__).resolve().parent;name=sys.argv[1];C=D/name;O=D/(name+'-videos')
manifest=json.loads((O/'VIDEO_MANIFEST.json').read_text());assert manifest['result']['passed']
records=[]
disclosure=json.loads((C/'DISCLOSURE.json').read_text())
disclosure['physics_pose_overwrite_scope']='The particle pose is never overwritten after reset. The robot uses the native ideal-reference joint servo, which writes robot joint states.'
disclosure['object_pose_overwrite_after_reset']=False
disclosure['robot_servo']='Bounded prescribed robot motion with physical finger joints and original adhesive reactions. A visible passive slotted receiving fixture provides needle clearance. Not a learned policy or original benchmark evaluation.'
(O/'DISCLOSURE.json').write_text(json.dumps(disclosure,indent=2))
shutil.copy2(C/'DISCLOSURE.json',O/'RAW_CAPTURE_DISCLOSURE.json')
for filename in ['physics_ticks.jsonl','timeline.jsonl']:
    dest=O/(filename+'.gz')
    with (C/filename).open('rb') as src,gzip.open(dest,'wb',compresslevel=5) as out:shutil.copyfileobj(src,out)
    records.append(dict(name=dest.name,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
for source in ['native/effective-physics.json','native/DEMO_SOLVER_OVERRIDE.json','REACTION_COMPENSATION.json','RELEASE_FIXTURE.json']:
    shutil.copy2(C/source,O/Path(source).name)
manifest['records']=records
manifest['capture_sources']={name:hashlib.sha256((C/name).read_bytes()).hexdigest()
    for name in ['script_snapshot.py','demo_bridge_snapshot.py','release_fixture_snapshot.py']}
manifest['original_RGB_directory']=str(C.resolve()/'frames')
manifest['physics_record_fields']='Every physics step: timestamp, pose, linear/angular velocity, commanded action, adhesive forces, contact/friction force sums and torques, separation, bond events.'
(O/'VIDEO_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(records))
