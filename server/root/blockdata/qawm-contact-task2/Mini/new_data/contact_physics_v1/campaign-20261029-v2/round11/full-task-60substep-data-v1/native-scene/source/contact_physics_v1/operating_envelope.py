"""Declared diagnostic command envelope; no object/contact state in projection."""
import numpy as np,json,hashlib
from .exploration_curricula import finite_separations
APERTURE_FLOOR_M=50.508729e-6
APERTURE_CEILING_M=.95e-3
DECLARED_DOWN_EXTENT_M=50.000052e-6
SUPPORT_CLEARANCE_M=.5e-6

def metadata(support_plane_z_m):
    result=dict(profile='diagnostic-local-contact-v1',aperture_min_m=APERTURE_FLOOR_M,aperture_max_m=APERTURE_CEILING_M,declared_tool_down_extent_m=DECLARED_DOWN_EXTENT_M,support_clearance_m=SUPPORT_CLEARANCE_M,declared_support_plane_z_m=float(support_plane_z_m),command_z_min_m=float(support_plane_z_m)+DECLARED_DOWN_EXTENT_M+SUPPORT_CLEARANCE_M,projection_inputs='Public commanded position/aperture plus fixed CAD/support calibration; no object/contact/success feedback',scope='Experiment operating domain; not a hardware limit or nominal benchmark')
    result['sha256']=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest();return result

def project_action(requested,commanded_position_m,commanded_aperture_m,cfg,support_plane_z_m):
    requested=np.asarray(requested,dtype=float)
    if requested.shape!=(5,) or not np.isfinite(requested).all() or np.abs(requested).max()>1:raise ValueError('Expected bounded finite requested5D action')
    position=np.asarray(commanded_position_m,dtype=float);aperture=float(commanded_aperture_m);floor=metadata(support_plane_z_m)['command_z_min_m']
    if position[2]<floor-1e-12 or aperture<APERTURE_FLOOR_M-1e-12:raise RuntimeError('Commanded state started outside declared envelope')
    effective=requested.copy();dz=cfg.max_translation_speed_m_s/cfg.control_hz;da=cfg.max_aperture_speed_m_s/cfg.control_hz
    effective[2]=(max(floor,position[2]+requested[2]*dz)-position[2])/dz
    target=np.clip(aperture+requested[4]*da,APERTURE_FLOOR_M,APERTURE_CEILING_M);effective[4]=(target-aperture)/da
    return np.clip(effective,-1.,1.)

def _rotation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q);return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def _transform(p,q):
    t=np.eye(4);t[:3,:3]=_rotation(q);t[:3,3]=p;return t

def declared_lowest(cad,finger_q_m):
    poses={};pending=list(cad['joints'])
    for _ in range(30):
        later=[]
        for j in pending:
            b0=j['body0'][0] if j['body0'] else None;b1=j['body1'][0] if j['body1'] else None
            if b1 is None:continue
            if b0 is not None and b0 not in poses:later.append(j);continue
            a=_transform(j['local_pos0_m'],j['local_rot0_wxyz']);b=_transform(j['local_pos1_m'],j['local_rot1_wxyz']);motion=np.eye(4)
            if j['type']=='PhysicsPrismaticJoint':motion['XYZ'.index(j['axis']),3]=finger_q_m
            poses[b1]=(np.eye(4) if b0 is None else poses[b0])@a@motion@np.linalg.inv(b)
        if len(later)==len(pending):break
        pending=later
    pinch=next(k for k in poses if k.endswith('/panda_fingertip_centered'));inverse=np.linalg.inv(poses[pinch]);extent=[]
    for mesh in cad['colliders']:
        t=inverse@poses[mesh['body_path']];v=np.asarray(mesh['local_vertices_m'])@t[:3,:3].T+t[:3,3];extent.append(v[:,2].max())
    return float(max(extent))

def boundary_geometry_audit(env,cad_path,out):
    from pathlib import Path
    cad_bytes=Path(cad_path).read_bytes();cad=json.loads(cad_bytes);extents=[declared_lowest(cad,q) for q in [0.,25e-6,50e-6]]
    if max(extents)>DECLARED_DOWN_EXTENT_M or max(extents)-min(extents)>1e-9:raise RuntimeError('Declared CAD extent differs from fixed envelope')
    positions=env.robot.data.body_pos_w[0].detach().cpu().numpy()/env.u;quaternions=env.robot.data.body_quat_w[0].detach().cpu().numpy();bounds=metadata(env.support_top_z_m);clearances=[]
    for mesh in cad['colliders']:
        name=mesh['body_path'].rsplit('/',1)[-1];index=env.robot.body_names.index(name);v=np.asarray(mesh['local_vertices_m'])@_rotation(quaternions[index]).T+positions[index];offset=float(v[:,2].min()-env.commanded_position_m[2]);clearances.append(bounds['command_z_min_m']+offset-env.support_top_z_m)
    report=dict(scope='Robot CAD and known support geometry only; no object/contact input. Virtual rigid translation to command_z boundary, before any collected action.',cad_sha256=hashlib.sha256(cad_bytes).hexdigest(),declared_relative_extent_cases_m=extents,projected_floor_mesh_clearances_m=clearances,envelope=bounds,passed=min(clearances)>=.49e-6)
    Path(out).write_text(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Boundary CAD clearance failed')
    return report

def physics_violation(diagnostic):
    summary=diagnostic.get('physics_rate_contact_summary')
    if summary is None:return dict(reason='missing_physics_rate_contact_audit')
    try:
        ticks=summary['physics_ticks'];counts=np.asarray(summary['contact_tick_counts'],dtype=object).reshape(-1);minimum=np.asarray(summary['minimum_separation_m'],dtype=object).reshape(-1)
        if isinstance(ticks,(bool,np.bool_)) or not isinstance(ticks,(int,np.integer)) or ticks<=0:raise ValueError('Invalid physics tick count')
        if len(counts)!=2 or len(minimum)!=2:raise ValueError('Expected two corresponding finger edges')
        for count,gap in zip(counts,minimum):
            if isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer)) or not 0<=count<=ticks:raise ValueError('Invalid edge contact count')
            if (count==0)!=(gap is None):raise ValueError('Contact minimum/count mismatch')
        values=finite_separations(minimum)
    except (KeyError,TypeError,ValueError):return dict(reason='invalid_physics_rate_contact_audit')
    if values and min(values)<-.1e-6:return dict(reason='finger_native_penetration',minimum_m=min(values),limit_m=-.1e-6)
    support=diagnostic.get('support')
    if support and support.get('shape')=='cube':
        radius=float(max(diagnostic['object_size_m']))*.5*np.sqrt(3);inside=np.all(np.abs(np.asarray(diagnostic['object_position_m'])[:2]-np.asarray(support['center_m'])[:2])+radius<=support['size_m']*.5)
        if inside and diagnostic['support_gap_m']<-.1e-6:return dict(reason='support_penetration_inside_declared_footprint',minimum_m=diagnostic['support_gap_m'],limit_m=-.1e-6)
    return None
