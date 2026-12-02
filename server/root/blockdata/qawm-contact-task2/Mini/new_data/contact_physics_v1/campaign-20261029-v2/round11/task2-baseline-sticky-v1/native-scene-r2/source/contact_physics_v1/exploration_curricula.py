"""Versioned random reset curricula and isolated pre-step collision QA."""
import numpy as np
CURRICULA={
 'wide-v1':dict(hand_x_um=[-15,15],hand_y_um=[-15,15],hand_z_um=[10,70],aperture_um=[80,140],object_xy_um=[-25,25]),
 'near-contact-v1':dict(hand_x_um=[-2,2],hand_y_um=[-.2,.2],hand_z_um=[0,2],aperture_um=[54.5,58],object_xy_um=[-5,5]),
}
def sample_reset(rng,name='wide-v1'):
    if name not in CURRICULA:raise ValueError('Unknown reset curriculum')
    if name=='wide-v1':
        # Preserve legacy RNG call order and distributions.
        offset=np.r_[rng.uniform(-15e-6,15e-6,2),rng.uniform(10e-6,70e-6)]
        opening=float(rng.uniform(80e-6,140e-6));source=rng.uniform(-25e-6,25e-6,2)
    else:
        spec=CURRICULA[name]
        offset=np.array([rng.uniform(*spec[key]) for key in ['hand_x_um','hand_y_um','hand_z_um']])*1e-6
        opening=float(rng.uniform(*spec['aperture_um']))*1e-6;source=rng.uniform(*spec['object_xy_um'],2)*1e-6
    return dict(hand_offset_m=offset,aperture_m=opening,object_offset_xy_m=source)

def triangle_box_audit(triangles_um,half_um):
    """Triangle/AABB SAT plus containment, evaluated before any physics tick."""
    tri=np.asarray(triangles_um,dtype=np.float64);half=float(half_um)
    if tri.ndim!=3 or tri.shape[1:]!=(3,3) or not len(tri):raise ValueError('Expected nonempty triangles')
    edges=tri[:,[1,2,0]]-tri
    axes=np.concatenate([np.broadcast_to(np.eye(3),(len(tri),3,3)),np.cross(edges[:,0],edges[:,1])[:,None],np.cross(edges[:,:,None,:],np.eye(3)[None,None]).reshape(len(tri),9,3)],axis=1)
    norm=np.linalg.norm(axes,axis=-1);proj=np.einsum('tac,tvc->tav',axes,tri);radius=half*np.abs(axes).sum(-1)
    separation=np.maximum(proj.min(-1)-radius,-radius-proj.max(-1));separation=np.where(norm>1e-14,separation/np.maximum(norm,1e-14),-np.inf)
    best=separation.max(-1);intersect=best<=1e-8
    # A containing closed collider can have no triangle crossing the box.
    ray=np.array([1.,.371,.127]);ray/=np.linalg.norm(ray);e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0];h=np.cross(np.broadcast_to(ray,e2.shape),e2);den=(e1*h).sum(-1);valid=np.abs(den)>1e-12
    inv=np.where(valid,1/np.where(valid,den,1.),0.);s=-tri[:,0];u=inv*(s*h).sum(-1);q=np.cross(s,e1);v=inv*(q*ray).sum(-1);t=inv*(e2*q).sum(-1)
    hits=valid&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-8);inside=bool(int(hits.sum())%2)
    return dict(triangle_count=len(tri),intersecting_triangles=int(intersect.sum()),object_center_inside_collider=inside,positive_separation_lower_bound_um=float(max(0.,best.min())),clear=bool(not intersect.any() and not inside))

def rigid_rotation_from_scaled_transform(matrix):
    """Remove positive uniform USD scale before extracting rigid orientation."""
    basis=np.asarray(matrix,dtype=np.float64)[:3,:3].T
    if not np.isfinite(basis).all():raise ValueError('Nonfinite authored transform')
    left,singular,right=np.linalg.svd(basis)
    rotation=left@right
    if singular.min()<=1e-12 or np.linalg.det(rotation)<=0:raise ValueError('Degenerate or reflected rigid-body transform')
    if np.ptp(singular)>1e-6*singular.mean():raise ValueError('Nonuniform scaled rigid-body transform is not supported by this audit')
    return rotation


def initial_geometry_audit(env,cad_output=None):
    """Read-only truth sidecar: never a policy feature or action input."""
    from pxr import UsdGeom,UsdPhysics,Gf
    from scipy.spatial.transform import Rotation
    stage=env.sim.stage;cache=UsdGeom.XformCache();body_pos=env.robot.data.body_pos_w[0].detach().cpu().numpy()/env.u;body_q=env.robot.data.body_quat_w[0].detach().cpu().numpy()
    center=env.ball.data.root_pos_w[0].detach().cpu().numpy()/env.u;qobj=env.ball.data.root_quat_w[0].detach().cpu().numpy();rotobj=Rotation.from_quat(np.roll(qobj,-1))
    rows=[];cad=[]
    for body_id in env.finger_body_ids:
        name=env.robot.body_names[body_id];body_path='/World/Robot/'+name;body=stage.GetPrimAtPath(body_path);world_to_body=cache.GetLocalToWorldTransform(body).GetInverse();rbody=Rotation.from_quat(np.roll(body_q[body_id],-1))
        for prim in stage.Traverse():
            path=str(prim.GetPath())
            if not path.startswith(body_path+'/MiniNeedle') or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
            enabled=prim.GetAttribute('physics:collisionEnabled')
            if enabled and enabled.Get() is False:continue
            kind=prim.GetTypeName();mesh=UsdGeom.Mesh(prim);approximation='original collision mesh'
            if mesh:
                pts=np.asarray(mesh.GetPointsAttr().Get(),dtype=float);ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int);counts=mesh.GetFaceVertexCountsAttr().Get();faces=[];cursor=0
                for count in counts:
                    face=ids[cursor:cursor+count];cursor+=count
                    faces.extend([[face[0],face[k],face[k+1]] for k in range(1,len(face)-1)])
            elif kind in ('Cylinder','Cone'):
                shape=UsdGeom.Cylinder(prim) if kind=='Cylinder' else UsdGeom.Cone(prim);rad=float(shape.GetRadiusAttr().Get())/np.cos(np.pi/64);height=float(shape.GetHeightAttr().Get());angle=np.arange(64)*2*np.pi/64
                lower=np.c_[rad*np.cos(angle),rad*np.sin(angle),np.full(64,-height/2)];upper=lower.copy();upper[:,2]=height/2
                if kind=='Cone':upper[:,:2]=0
                pts=np.r_[lower,upper,[[0,0,-height/2],[0,0,height/2]]];faces=[]
                for k in range(64):
                    j=(k+1)%64;faces.extend([[k,j,64+j],[k,64+j,64+k],[128,j,k],[129,64+k,64+j]])
                axis=str(shape.GetAxisAttr().Get())
                if axis=='X':pts=pts[:,[2,0,1]]
                elif axis=='Y':pts=pts[:,[1,2,0]]
                approximation='circumscribed 64-sided primitive; positive clearance is conservative'
            else:raise RuntimeError('Unsupported collision primitive for initial safety audit: '+path+' '+kind)
            mesh_world=cache.GetLocalToWorldTransform(prim);body_auth=cache.GetLocalToWorldTransform(body);auth_rotation=Rotation.from_matrix(rigid_rotation_from_scaled_transform(body_auth));auth_origin=np.asarray(body_auth.Transform(Gf.Vec3d(0,0,0)))
            authored_world=np.array([mesh_world.Transform(Gf.Vec3d(*map(float,point))) for point in pts]);local=auth_rotation.inv().apply(authored_world-auth_origin)/env.u
            cad.append(dict(body_path=body_path,collider_path=path,local_vertices_m=local.tolist(),triangles=np.asarray(faces).tolist(),geometry=approximation))
            world=rbody.apply(local)+body_pos[body_id];box=rotobj.inv().apply(world-center)*1e6
            result=triangle_box_audit(box[np.asarray(faces)],env.cfg.ball_radius_m*1e6);result.update(path=path,geometry=approximation);rows.append(result)
    if len(rows)<4:raise RuntimeError('Initial geometry audit missed original needle colliders')
    if cad_output is not None:
        from pathlib import Path
        import json
        destination=Path(cad_output)
        if not destination.exists():
            joints=[]
            for prim in stage.Traverse():
                if not str(prim.GetPath()).startswith('/World/Robot') or not prim.IsA(UsdPhysics.Joint):continue
                joint=UsdPhysics.Joint(prim);q0=joint.GetLocalRot0Attr().Get();q1=joint.GetLocalRot1Attr().Get()
                joints.append(dict(path=str(prim.GetPath()),name=prim.GetName(),type=prim.GetTypeName(),body0=[str(x) for x in joint.GetBody0Rel().GetTargets()],body1=[str(x) for x in joint.GetBody1Rel().GetTargets()],local_pos0_m=(np.asarray(joint.GetLocalPos0Attr().Get())/env.u).tolist(),local_pos1_m=(np.asarray(joint.GetLocalPos1Attr().Get())/env.u).tolist(),local_rot0_wxyz=[q0.GetReal(),*q0.GetImaginary()],local_rot1_wxyz=[q1.GetReal(),*q1.GetImaginary()],axis=prim.GetAttribute('physics:axis').Get()))
            destination.write_text(json.dumps(dict(scope='Declared robot-only local CAD and joint topology; no object pose or contact points',units='local mesh/anchor meters; quaternion wxyz',colliders=cad,joints=joints,needle_metadata=env.manifest['needles']),indent=2))
    tips=np.asarray(env.diagnostics()['finger_tip_positions_m']);grip=tips[1]-tips[0];grip/=np.linalg.norm(grip)
    return dict(scope='Pre-physics diagnostic geometry only; excluded from policy/training shard',physics_ticks=env.physics_ticks,gripper_axis_world=grip.tolist(),colliders=rows,clear=all(x['clear'] for x in rows),minimum_positive_mesh_clearance_um=min(x['positive_separation_lower_bound_um'] for x in rows))

def finite_separations(values):
    """Native PhysX N-by-1 or summary optional values; missing is not zero."""
    if values is None:return []
    result=[]
    for value in np.asarray(values,dtype=object).reshape(-1):
        if value is None:continue
        number=float(value)
        if not np.isfinite(number):raise ValueError('Nonfinite contact separation')
        result.append(number)
    return result

def _atomic_rows(path,rows):
    from pathlib import Path
    import json
    path=Path(path);temporary=path.with_suffix('.json.tmp');temporary.write_text(json.dumps(rows,indent=2));temporary.replace(path)

def near_contact_preflight(env,out):
    from pathlib import Path
    rows=[]
    for side in [-1,1]:
        env.reset(seed=2026103000+side,hand_offset_m=np.array([2e-6,side*.2e-6,0.]),aperture_m=54.5e-6,object_offset_xy_m=np.zeros(2))
        before=initial_geometry_audit(env,Path(out).with_name('declared-robot-colliders.json'))
        before['support_gap_before_m']=env.diagnostics()['support_gap_m'];before['clear']=before['clear'] and before['support_gap_before_m']>=-2e-9
        row=dict(case=side,before_any_physics=before,isolated_initial_diagnostic=env.diagnostics(),isolated_initial_finger_body_state=env.finger_contact_diagnostic());rows.append(row);_atomic_rows(out,rows)
        if not before['clear']:raise RuntimeError('Initial curriculum mesh overlap before settle')
        env._physics_tick(np.zeros(5))
        contacts=env.finger_contact_diagnostic();gaps=[z for contact in contacts.get('contacts',[]) for z in finite_separations(contact.get('separation_m'))]
        row['after_one_diagnostic_tick']=dict(finger_contact=contacts,diagnostic=env.diagnostics(),min_finger_separation_m=min(gaps) if gaps else None);_atomic_rows(out,rows)
        if (gaps and min(gaps)<-2e-9) or row['after_one_diagnostic_tick']['diagnostic']['support_gap_m']<-1e-7:raise RuntimeError('Near-contact preflight developed penetration >2nm or support overlap')
    return rows
