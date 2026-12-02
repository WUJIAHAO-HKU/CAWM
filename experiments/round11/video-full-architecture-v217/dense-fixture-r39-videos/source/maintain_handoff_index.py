"""Register the verified continuous-physics delivery without relabeling model evidence."""
from pathlib import Path
import json, sys

D = Path(__file__).resolve().parent
name = sys.argv[1]
out = D / (name + '-videos')
result = json.loads((out / 'RESULT.json').read_text())
manifest = json.loads((out / 'VIDEO_MANIFEST.json').read_text())
qa = json.loads((out / 'LOCAL_VIDEO_QA.json').read_text())
assert result['passed'] and len(qa) == 4
root = D.parents[2] / 'qawm-project-handoff-20261104' / 'video_materials'
index = root / 'VIDEO_PATH_INDEX.json'
data = json.loads(index.read_text(encoding='utf-8-sig'))
if 'superseded_v216' not in data:
    keys = [k for k in data if k.startswith('new_') or k.startswith('raw_NPZ') or k == 'frame_retrieval']
    old = {k: data.pop(k) for k in keys}
    old['status'] = 'Deprecated low-rate scripted visualization; retained for provenance, not the continuous-physics delivery.'
    data['superseded_v216'] = old
data['current_continuous_physics_delivery'] = {
    'run': name,
    'type': 'SCRIPTED_PHYSICS_WITH_ILLUSTRATIVE_OVERLAYS_NOT_MODEL_RESULTS',
    'scene': '50 um cube, 350 um support, original target location, visible passive needle-clearance slots',
    'scene_scope': 'Isolated demonstration variant; does not replace the original benchmark or trained-model evidence.',
    'local_directory': str(out),
    'local_archive': str(D / (name + '-continuous-physics-delivery.zip')),
    'local_sources': str(D),
    'remote_sources': '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-full-architecture-v217',
    'remote_raw_RGB': manifest['original_RGB_directory'],
    'outputs': [str(out / f['name']) for f in manifest['files']],
    'per_physics_tick_record': str(out / 'physics_ticks.jsonl.gz'),
    'RGB_timeline': str(out / 'timeline.jsonl.gz'),
    'result': result,
    'sampling': {'RGB_Hz': 120, 'physics_Hz': 1200, 'normal_fps': 60, 'slow_fps': 30, 'slow_playback': 0.25,
                 'repeated_frames_added': False, 'optical_flow_used': False},
    'local_decode_QA': qa,
    'description': 'RGB, object motion and forces are recorded physics. History, graph probabilities, candidate alternatives and budget schedules are illustrative.'
}
index.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
(root / 'CONTINUOUS_PHYSICS_VIDEO_UPDATE.txt').write_bytes((out / 'README.txt').read_bytes())
print(index)
