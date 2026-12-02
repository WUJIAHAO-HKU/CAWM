"""Audit actual per-tick observations, not interpolated video coordinates."""
import argparse,json
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('capture',type=Path);a=ap.parse_args()
rows=[json.loads(l) for l in (a.capture/'physics_ticks.jsonl').read_text().splitlines()]
p=np.array([r['position_m'] for r in rows]);v=np.array([r['velocity_m_s'] for r in rows]);t=np.array([r['time_s'] for r in rows])
d=np.linalg.norm(np.diff(p,axis=0),axis=1);dt=np.diff(t)
res=np.linalg.norm(np.diff(p,axis=0)-v[1:]*dt[:,None],axis=1)
def peak(x):return float(np.max(x))
report=dict(samples=len(rows),duration_s=float(t[-1]),distinct_tick_count=len(set(r['tick'] for r in rows)),
    max_tick_displacement_um=peak(d)*1e6,max_speed_um_s=peak(np.linalg.norm(v,axis=1))*1e6,
    max_position_velocity_residual_um=peak(res)*1e6,
    max_angular_velocity_rad_s=peak(np.linalg.norm([r['angular_velocity_rad_s'] for r in rows],axis=1)),
    minimum_support_gap_um=min(r['support_gap_m'] for r in rows)*1e6,
    largest_steps=[dict(tick=rows[i+1]['tick'],stage=rows[i+1]['stage'],time_s=rows[i+1]['time_s'],
        displacement_um=float(d[i]*1e6),velocity_residual_um=float(res[i]*1e6)) for i in np.argsort(d)[-10:][::-1]],
    interpretation='Large finite-step displacement is not by itself proof of teleportation. Residual compares displacement to post-step velocity; contact stabilization can also contribute.')
report['stages']={}
tips=np.asarray([r['tips'] for r in rows])
tip_steps=np.linalg.norm(np.diff(tips,axis=0),axis=2)
report['max_fingertip_tick_displacement_um']=peak(tip_steps)*1e6
fixture=[r['finger_fixture_forces_N'] for r in rows if 'finger_fixture_forces_N' in r]
if fixture:report['max_finger_fixture_contact_force_nN']=peak(np.linalg.norm(np.asarray(fixture),axis=-1))*1e9
report['minimum_true_needle_clearance_um']=min(r['needle_clearance_m'] for r in rows)*1e6
report['minimum_contact_separation_um']={}
for slot,label in enumerate(['support','left_finger','right_finger']):
    values=[r['contacts'][slot]['minimum_separation_m'] for r in rows
        if r['contacts'][slot]['minimum_separation_m'] is not None]
    report['minimum_contact_separation_um'][label]=min(values)*1e6 if values else None
report['bond_events']=[]
for i,r in enumerate(rows[1:],1):
    if r['bonds']!=rows[i-1]['bonds']:
        window=rows[max(0,i-120):min(len(rows),i+121)]
        report['bond_events'].append(dict(tick=r['tick'],time_s=r['time_s'],stage=r['stage'],
            before=rows[i-1]['bonds'],after=r['bonds'],
            window_peak_speed_um_s=max(float(np.linalg.norm(w['velocity_m_s']))*1e6 for w in window),
            window_peak_adhesive_force_nN=max(float(np.linalg.norm(f))*1e9 for w in window for f in w['adhesion']['pair_forces_n'].values())))
for name in dict.fromkeys(r['stage'] for r in rows):
    ix=np.array([r['stage']==name for r in rows]);step_ix=ix[1:]&ix[:-1]
    report['stages'][name]=dict(samples=int(ix.sum()),max_tick_displacement_um=peak(d[step_ix])*1e6 if step_ix.any() else 0,
        max_speed_um_s=peak(np.linalg.norm(v[ix],axis=1))*1e6)
opened=[r for r in rows if r['stage']=='OPENING STILL ADHERES']
if opened:
    last=[r for r in opened if r['time_s']>=opened[-1]['time_s']-.2]
    report['open_probe_last_0p2s']=dict(
        left_contact_peak_nN=max(float(np.linalg.norm(r['contacts'][1]['summed_force_N']))*1e9 for r in last),
        adhesive_right_bond_active_fraction=sum(r['bonds'][1]['active'] for r in last)/len(last),
        minimum_tip_distance_um=min(float(np.linalg.norm(np.subtract(r['tips'][1],r['tips'][0])))*1e6 for r in last))
if (a.capture/'timeline.jsonl').exists():
    frames=[json.loads(l) for l in (a.capture/'timeline.jsonl').read_text().splitlines()]
    if frames and frames[0]['physics_tick']==0:
        initial=np.asarray(frames[0]['object_position_m'])
        report['reset_transition']=dict(
            displacement_to_first_physics_tick_um=float(np.linalg.norm(p[0]-initial)*1e6),
            initial_tick_speed_um_s=float(np.linalg.norm(v[0])*1e6),
            scope='Reset-to-first-step transition is reported separately from differences between logged physics steps. The unmodified recording retains this transition.')
    if len(frames)>1:
        positions=np.asarray([r['object_position_m'] for r in frames])
        fd=np.linalg.norm(np.diff(positions,axis=0),axis=1)*1e6
        quats=np.asarray([r['quaternion_wxyz'] for r in rows])
        assert all(r['tick']==i+1 for i,r in enumerate(rows))
        fq=quats[np.maximum(0,np.array([r['physics_tick'] for r in frames])-1)]
        fq=fq/np.linalg.norm(fq,axis=1,keepdims=True)
        angles=np.degrees(2*np.arccos(np.clip(np.abs(np.sum(fq[1:]*fq[:-1],axis=1)),0,1)))
        report['RGB_sampling']=dict(frames=len(frames),unique_timestamps=len(set(r['time_s'] for r in frames)),
            max_adjacent_frame_displacement_um=float(fd.max()),
            max_adjacent_frame_rotation_degrees=float(angles.max()),
            largest_displacement_at_time_s=frames[int(fd.argmax())+1]['time_s'])
(a.capture/'MOTION_AUDIT.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
