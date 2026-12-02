from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent
W=D.parents[3]
P=W/'outputs/qawm-project-handoff-20261104/video_materials/VIDEO_PATH_INDEX.json'
data=json.loads(P.read_text(encoding='utf-8-sig'))
name=sys.argv[1];O=D/(name+'-videos')
state=data['active_flat_platform_revision']
state.update(current_run=name,status='Full physical recording in progress; no accepted complete symmetric-opening video yet')
state['requirements']=[v for v in state['requirements'] if v!='separate feedback correction after opening']
state['prior_results'].update({
 'flat-symmetric-align-short-r5':'Detached and stable, but final XY error about 14.38 um; failed 10 um tolerance.',
 'flat-symmetric-return-short-r6':'Detached during supported shear; stable, but final XY error 55.8777 um; failed 10 um tolerance.',
 'flat-symmetric-full-r7':'Not launched: r6 failed the predeclared target tolerance.'})
if (O/'LOCAL_VIDEO_QA.json').exists():
 manifest=json.loads((O/'VIDEO_MANIFEST.json').read_text())
 if data['current_continuous_physics_delivery']['run']!=name:
  data.setdefault('superseded_continuous_deliveries',[]).append(data['current_continuous_physics_delivery'])
 data['current_continuous_physics_delivery']=dict(run=name,
  type='SCRIPTED_PHYSICS_WITH_ILLUSTRATIVE_OVERLAYS_NOT_MODEL_RESULTS',
  scene='50 um cube, original 350 um flat support, symmetric opening at fixed commanded wrist pose; no slots',
  status='Recorded, decoded and checked; scripted demonstration, not learned-policy evaluation',
  local_directory=str(O),local_archive=str(D/(name+'-flat-platform-delivery.zip')),
  local_sources=str(D),remote_sources='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-flat-release-v218',
  remote_raw_RGB=manifest['original_RGB_directory'],
  outputs=[str(O/f['name']) for f in manifest['files']],
  result=manifest['result'],local_decode_QA=json.loads((O/'LOCAL_VIDEO_QA.json').read_text()),
  sampling=dict(RGB_Hz=120,physics_Hz=1200,normal_fps=60,slow_fps=30,slow_playback=.25,repeated_frames_added=False,optical_flow_used=False),
  description='Simulator-state feedback script; recorded RGB and contact dynamics. History, probabilities, candidate hypotheses and allocation schedule are illustrative.')
 state['status']='Completed, see current_continuous_physics_delivery'
P.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print(P)
