from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,zipfile,shutil

D=Path(__file__).resolve().parent
L=D.parent/'qawm-contact-paper-cvpr2026/round11'
N=L/'video-full-architecture-v216'
V=D/'video_materials'
(V/'new_illustrative_sources').mkdir(parents=True,exist_ok=True)
(V/'new_illustrative_videos').mkdir(exist_ok=True)
(V/'mechanical_capture_records').mkdir(exist_ok=True)
for name in ['capture_scripted_mechanism.py','render_mechanism_videos.py','download_final_videos.py','launch_capture_eb_r4.sh','CACHE_RECLAIM.json']:
    shutil.copy2(N/name,V/'new_illustrative_sources'/name)
manifest=json.loads((N/'illustrative-videos/VIDEO_MANIFEST.json').read_text())
assert manifest['events']['open']==33 and manifest['events']['shear']==49
for row in manifest['files']:
    source=N/'illustrative-videos'/row['name']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
    shutil.copy2(source,V/'new_illustrative_videos'/source.name)
for name in ['VIDEO_MANIFEST.json','MECHANISM_EVENTS.json','ILLUSTRATIVE_BUDGET_SCHEDULE.json','LOCAL_VIDEO_VALIDATION.json']:
    shutil.copy2(N/'illustrative-videos'/name,V/'new_illustrative_videos'/name)
capture=N/'scripted-mechanism-eb-r4'
for source in capture.iterdir():
    if source.is_file() and source.suffix in {'.json','.jsonl','.py'}:
        shutil.copy2(source,V/'mechanical_capture_records'/source.name)
for name in ['r1-probe.json','r1-timeline.jsonl']:
    shutil.copy2(N/name,V/'mechanical_capture_records'/name)
index=json.loads((V/'VIDEO_PATH_INDEX.json').read_text(encoding='utf-8'))
index.update(new_outputs=[str(N/'illustrative-videos'/r['name']) for r in manifest['files']],
    new_simulation_result=manifest['probe'],new_simulated_seconds=8.3,new_playback_seconds=33.6,
    raw_NPZ_location=json.loads((capture/'RAW_FRAME_MANIFEST.json').read_text())['root']+'/frames',
    raw_NPZ_files_in_package=False,
    frame_retrieval='Use the authorized EBCloud connection and RAW_FRAME_MANIFEST.json; original RGB NPZ files remain on the server.')
(V/'VIDEO_PATH_INDEX.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
files=[D/'QAWM_Contact_Project_Handoff.docx',D/'paths.json',D/'connection_commands.txt']
from v225_handoff import sync
sync(D)
from v226_handoff import sync as sync_eval
sync_eval(D)
pages=json.loads((D/'qa/RENDER.json').read_text(encoding='utf-8'))['pages']
for name in ['paper_snapshot','synthetic','implementation_v215','evidence','video_materials','task2_baseline_v226','results_archive_v1','results_archive_v2','visual_evidence_v3','training_compat_v4','unified_compat_v5','episode_linkage_v6','executable_bindings_v7','generation_chain_v8','recovery_v9','ablation_single_v10','budget_grid_v11','results_update_v12','supplement_v13']:
    files.extend(sorted(p for p in (D/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and 'reproduced' not in p.parts))
entries=[dict(path=p.relative_to(D).as_posix(),bytes=p.stat().st_size,
              sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
receipt=dict(created_at=datetime.now(timezone.utc).isoformat(),document_pages=pages,
    type='QAWM Contact handoff with original video provenance and scripted mechanism demonstrations',
    synthetic_notice='Synthetic charts and new illustrative videos are not learned-model experimental results.',
    source_frames='Original NPZ frames stay on EBCloud; video_materials includes their index and hashes.',
    files=entries,manifest_scope='All packaged files except MANIFEST.json itself')
(D/'MANIFEST.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
files.append(D/'MANIFEST.json')
z=D/'QAWM_Contact_Project_Handoff_20261104.zip'
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for p in files:out.write(p,p.relative_to(D))
with zipfile.ZipFile(z) as check:assert check.testzip() is None
print(json.dumps(dict(files=len(files),archive_bytes=z.stat().st_size,document_pages=pages)))
