"""Build a new content-verified scene from the frozen nominal parent."""
import hashlib,json,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
PLAN=S/'jobs/M0-frozen-current-v213-final_test-H10/plan.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def build():
    plan=json.loads(PLAN.read_text())
    parent=Path(plan['native_scene']['path'])
    m=parent/'source-manifest.json'
    assert sha(m)==plan['native_scene']['sha256']
    manifest=json.loads(m.read_text())
    out=D/'native-scene-r3'
    temp=D/'native-scene.build'
    temp.mkdir()
    for name,digest in manifest['files'].items():
        source=parent/name
        assert sha(source)==digest,name
        dest=temp/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(source,dest)
    src=temp/'source/contact_physics_v1'
    env=src/'arm_environment.py'
    original=env.read_text()
    def insert(before,code):
        nonlocal original
        assert original.count(before)==1,before
        original=original.replace(before,code+before)
    insert('from .adhesion import','from .persistent_surface import SurfaceBond, rotation as bond_rotation\n')
    insert('        c=self.cfg;self.episode_id=int(seed);','        self.surface_bonds=[SurfaceBond(), SurfaceBond()]\n')
    # In initialization no physics tick should require an explicit user reset.
    insert('        for side,body_id,filter_index,key,sign in', '        candidates=[None,None]\n')
    insert('                center=np.average(contact_points,axis=0,weights=weights)',
           '                touching=(gaps<=0.) & (gaps>=-self.cfg.adhesion_overlap_tolerance_m)\n'
           '                if np.any(touching): candidates[filter_index]=contact_points[touching].mean(axis=0)\n')
    insert('        ball_force=torch.as_tensor(object_force', '''        if not hasattr(self,'surface_bonds'):
            self.surface_bonds=[SurfaceBond(), SurfaceBond()]
        for i,body in enumerate(self.finger_body_ids):
            # Right jaw has a persistent adhesive pad. The opposite jaw keeps
            # the nominal finite-range attraction. This is a fixed material map.
            if i!=1:continue
            origin=self.robot.data.body_pos_w[0,body].detach().cpu().numpy()/self.u
            R=bond_rotation(self.robot.data.body_quat_w[0,body].detach().cpu().numpy())
            f,point=self.surface_bonds[i].step(bp,bond_rotation(object_quat),origin,R,
                candidates[i],self.cfg.dt,self.cfg.ball_mass_kg)
            if not np.any(f):continue
            local=local_com_position(self.robot.root_physx_view.get_coms(),body)/self.u
            com=origin+R@local
            object_force+=f
            object_torque+=np.cross(point-object_com,f)
            finger_forces[0,body]+=torch.as_tensor(-f*self.force_units,device=self.device,dtype=finger_forces.dtype)
            finger_torques[0,body]+=torch.as_tensor(np.cross(point-com,-f)*self.torque_units,device=self.device,dtype=finger_torques.dtype)
            key=('left_finger','right_finger')[i]
            net=np.array(self._adhesion_pair_forces_n[key])+f
            self._adhesion_pair_forces_n[key]=net.tolist()
            self._adhesion_pair_magnitudes_n[key]=float(np.linalg.norm(net))
            self._adhesion_pair_sources[key]='persistent-contact'
''')
    insert("            contact_law=", """            persistent_bonds=[dict(active=b.anchors is not None,formed=b.formed,broken=b.broken)
                for b in getattr(self,'surface_bonds',[])],
""")
    original=original.replace("Native PhysX dry contact plus synthetic finite-range attraction","Native PhysX contact, finite-range attraction and breakable finger surface bonds")
    compile(original,str(env),'exec')
    env.write_text(original)
    shutil.copyfile(D/'bond.py',src/'persistent_surface.py')
    for p in (env,src/'persistent_surface.py'):
        manifest['files'][str(p.relative_to(temp))]=sha(p)
    manifest['condition']='task2-persistent-right-pad-v1.2'
    manifest['nominal_parent']=plan['native_scene']
    (temp/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
    if out.exists():
        assert sha(out/'source-manifest.json')==sha(temp/'source-manifest.json')
        shutil.rmtree(temp)
    else:temp.rename(out)
    cfg=dict(condition=manifest['condition'],nominal_plan=str(PLAN),native_scene=dict(path=str(out),sha256=sha(out/'source-manifest.json')),parent=plan['native_scene'])
    (D/'CONDITION.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps(cfg))
if __name__=='__main__':build()

