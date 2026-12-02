"""New SYNTHETIC Task1 release-protocol fixture in native Isaac/PhysX.

Uses a circular-envelope shaft/bore, not the historical Task1 mesh/controller.
Insertion is prescribed; after release the shaft is dynamic. This is a mechanical
replay test, never a learned-policy success or an original-episode reconstruction.
"""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,subprocess,time
import numpy as np
def law(gap,peak):
    g=max(0.,float(gap));s=np.clip((g-10e-9)/10e-9,0.,1.)
    return peak*(1e-9/(1e-9+g))**2*(1-s*s*(3-2*s))
def score(a,dt):
    tail=a[-int(round(1/dt)):];err=np.linalg.norm(tail[:,1:3],axis=1)
    checks=dict(one_second=len(tail)*dt>=1-1e-9,center_within_clearance=bool(np.all(err<=.7265e-6)),
      support=bool(np.all(np.abs(tail[:,3]-125e-6)<=.5e-6)),
      drift=bool(np.max(np.linalg.norm(tail[:,1:4]-tail[0,1:4],axis=1))<=2e-6),
      slow=bool(np.all(np.linalg.norm(tail[:,8:11],axis=1)<=2e-6)),
      rotation_stable=bool(np.all(np.linalg.norm(tail[:,11:14],axis=1)<=.05)),
      withdrawn=bool(np.all(tail[:,16]>=20e-6)),adhesion_released=bool(np.all(np.abs(tail[:,14:16])<1e-14)))
    return dict(success=all(checks.values()),checks=checks,mean_center_error_um=float(err.mean()*1e6))
def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
    while True:
        fcntl.flock(lease,fcntl.LOCK_EX)
        busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        if not busy:break
        fcntl.flock(lease,fcntl.LOCK_UN);time.sleep(5)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':320,'height':240})
    try:
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCylinder,FixedCuboid,DynamicCuboid
        from isaacsim.core.prims import RigidPrim
        from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
        L=1000.;M=1e9;T=np.sqrt(L);dt=1/24000;force_scale=M*L/(T*T)
        w=World(physics_dt=dt*T,rendering_dt=T/60,stage_units_in_meters=1.,backend='numpy')
        w.get_physics_context().set_gravity(-9.81*L/(T*T))
        w.get_physics_context().enable_stablization(True)
        stage=w.stage
        r=23.149e-6/2;h=250e-6;ri=24.602e-6/2;ro=120e-6;seat_h=60e-6
        # Static annular triangle mesh: preserve the open bore (no convex hull).
        n=64;verts=[]
        for z in (0.,seat_h):
            for rad in (ri/np.cos(np.pi/n),ro):
                for k in range(n):verts.append(Gf.Vec3f(rad*np.cos(2*np.pi*k/n)*L,rad*np.sin(2*np.pi*k/n)*L,z*L))
        faces=[]
        for k in range(n):
            j=(k+1)%n
            for x0,x1,x2,x3 in ((k,j,n+j,n+k),(2*n+k,3*n+k,3*n+j,2*n+j),(k,2*n+k,2*n+j,j),(n+k,n+j,3*n+j,3*n+k)):
                faces.extend([x0,x1,x2,x0,x2,x3])
        mesh=UsdGeom.Mesh.Define(stage,'/World/Receiver');mesh.CreatePointsAttr(verts)
        mesh.CreateFaceVertexCountsAttr([3]*(len(faces)//3));mesh.CreateFaceVertexIndicesAttr(faces)
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
        w.scene.add(FixedCuboid('/World/Floor',position=np.array([0,0,-5e-6])*L,scale=np.array([240e-6,240e-6,10e-6])*L,size=1.,color=np.array([.4,.5,.6])))
        shaft=w.scene.add(DynamicCylinder('/World/Shaft',radius=r*L,height=h*L,position=np.array([0,0,h/2+100e-6])*L,mass=7800*np.pi*r*r*h*M))
        jaws=[];jaw_half=5e-6
        for side,x in [('Left',-1),('Right',1)]:
            ob=w.scene.add(DynamicCuboid('/World/'+side,name=side,position=np.array([x*(r+jaw_half),0,h/2+100e-6])*L,scale=np.array([10e-6,20e-6,40e-6])*L,size=1.,mass=.01))
            UsdPhysics.RigidBodyAPI(ob.prim).CreateKinematicEnabledAttr(True);jaws.append(ob)
        for prim in (shaft.prim,mesh.GetPrim(),*[j.prim for j in jaws]):
            coll=PhysxSchema.PhysxCollisionAPI.Apply(prim);coll.CreateContactOffsetAttr(1e-8*L);coll.CreateRestOffsetAttr(0.)
        body=UsdPhysics.RigidBodyAPI(shaft.prim);body.CreateKinematicEnabledAttr(True)
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(shaft.prim)
        rb.CreateSolverPositionIterationCountAttr(64);rb.CreateSolverVelocityIterationCountAttr(64)
        # Sleep/stabilization thresholds expressed in physical speed units.
        rb.CreateSleepThresholdAttr(.5*(1e-6*L/T)**2)
        rb.CreateStabilizationThresholdAttr(.5*(10e-6*L/T)**2)
        w.reset()
        view=RigidPrim('/World/Shaft',track_contact_forces=True);view.initialize()
        manifest=dict(data_origin='SYNTHETIC_NATIVE_TASK1_RELEASE_V16',task='Task1',formal=False,
          controller='prescribed insertion, then native dynamic release; no learned policy',
          geometry='new circular-envelope fixture, not historical mesh replay',shaft_diameter_m=2*r,bore_diameter_m=2*ri,shaft_length_m=h,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),physics='native Isaac PhysX',
          solver_position_iterations=64,solver_velocity_iterations=64,solver_stabilization=True,max_duration_s=10,dt_s=dt,length_scale=L,mass_scale=M,time_scale=T,force_scale=force_scale,physical_sleep_speed_m_s=1e-6,physical_stabilization_speed_m_s=10e-6,material_calibrated=False,
          adhesion=dict(law='regularized inverse square + smooth cutoff',regularizer_m=1e-9,taper_start_m=10e-9,cutoff_m=20e-9,peaks_n=[1e-9,25e-9]),
          columns=['time_s','x_m','y_m','z_m','qw','qx','qy','qz','vx_m_s','vy_m_s','vz_m_s','wx_rad_s','wy_rad_s','wz_rad_s','left_attraction_n','right_attraction_n','tool_clearance_m','contact_fx_n','contact_fy_n','contact_fz_n'],
          previous_paper_episodes_replayed=False)
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2));stage.GetRootLayer().Export(str(out/'scene.usda'))
        rows=[];commands=[]
        for i in range(240000):
            t=i*dt
            if i<24000:
                z=h/2+100e-6*(1-t)
                shaft.set_world_pose(position=np.array([0,0,z])*L)
            elif i==24000:
                body.GetKinematicEnabledAttr().Set(False)
            # Simultaneous symmetric opening then upward withdrawal.
            opening=30e-6*np.clip((t-1.05)/.75,0,1)
            lift=60e-6*np.clip((t-1.8)/.4,0,1)
            jz=h/2+(100e-6*(1-t) if t<1 else 0)+lift
            jawp=np.array([[-r-jaw_half-opening,0,jz],[r+jaw_half+opening,0,jz]])
            for ob,pos in zip(jaws,jawp):ob.set_world_pose(position=pos*L)
            pos,q=shaft.get_world_pose();p=pos/L
            # Local side-plane gap; finite jaw/shaft overlap controls eligibility.
            gaps=[p[0]-r-(jawp[0,0]+jaw_half),(jawp[1,0]-jaw_half)-(p[0]+r)]
            eligible=abs(jz-p[2])<h/2+20e-6
            forces=np.array([law(gaps[0],1e-9),law(gaps[1],25e-9)]) if eligible else np.zeros(2)
            if t>=1 and np.any(forces>0):view.apply_forces(np.array([[(forces[1]-forces[0])*force_scale,0,0]],np.float32),is_global=True)
            w.step(render=False)
            pos,q=shaft.get_world_pose();vel=shaft.get_linear_velocity()*T/L;omega=shaft.get_angular_velocity()*T
            contact=view.get_net_contact_forces(dt=dt*T)[0]/force_scale
            row=np.r_[t+dt,pos/L,q,vel,omega,forces,min(gaps),contact]
            if not np.isfinite(row).all():raise RuntimeError('Nonfinite native state')
            rows.append(row);commands.append(np.r_[t,jawp.ravel(),t<1])
        array=np.array(rows);np.savez_compressed(out/'native_trace.npz',state=array,commands=np.array(commands))
        result=dict(manifest=manifest['data_origin'],endpoint=score(array,dt),rows=len(array),
          max_step_um=float(np.max(np.linalg.norm(np.diff(array[:,1:4],axis=0),axis=1))*1e6),
          force_nonzero_samples=int(np.count_nonzero(array[:,14:16])),task1_original_replay_verified=False)
        if a.compare:
            other=np.load(Path(a.compare)/'native_trace.npz')['state'];delta=np.max(np.abs(other-array),axis=0)
            result['fresh_process_replay']=dict(max_column_difference=delta.tolist(),same_shape=other.shape==array.shape,
               position_agreement_0_1um=bool(np.max(delta[1:4])<=.1e-6),force_agreement_1e_14N=bool(np.max(delta[14:16])<=1e-14))
        (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    finally:app.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--compare');main(p.parse_args())
