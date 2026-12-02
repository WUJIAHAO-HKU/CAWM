"""Stage-only declared convex slabs; runtime properties must match SDF baseline."""
import json,hashlib
from pathlib import Path
import numpy as np

def runtime_properties(env):
    result={}
    for name,asset in [('robot',env.robot),('object',env.ball)]:
        view=asset.root_physx_view;values={}
        for getter in ['get_masses','get_coms','get_inertias','get_dof_stiffnesses','get_dof_dampings','get_dof_max_forces','get_dof_max_velocities']:
            if hasattr(view,getter):values[getter]=getattr(view,getter)().detach().cpu().clone()
        result[name]=values
    return result

def serial_properties(snapshot):
    return {asset:{name:value.tolist() for name,value in values.items()} for asset,values in snapshot.items()}

def assert_same_properties(before,after):
    import torch
    if before.keys()!=after.keys():raise RuntimeError('Runtime actor set changed')
    for asset in before:
        if before[asset].keys()!=after[asset].keys():raise RuntimeError('Runtime property getter set changed')
        for name,value in before[asset].items():
            if not torch.equal(value,after[asset][name]):raise RuntimeError('Proxy changed runtime '+asset+'/'+name)

def shape_readbacks(view):
    result={}
    for name in ['max_shapes','num_shapes']:
        try:
            value=getattr(view,name,None);result[name]=int(value) if value is not None and not callable(value) else None
        except (TypeError,ValueError):result[name]=None
    return result

def apply_proxy(env,definition_path,output,phase_callback=lambda phase:None):
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Sdf,Gf
    definition_path=Path(definition_path);definition=json.loads(definition_path.read_text());output=Path(output)
    if definition['surface_error_bound_um']>.0881 or definition['total_tip_convex_shapes']!=48:raise ValueError('Unreviewed proxy geometry')
    phase_callback('baseline_runtime_property_snapshot')
    before=runtime_properties(env);old_handles=(env.robot.root_physx_view,env.ball.root_physx_view,env.ball_finger_contacts,env.ball_table_contacts)
    original_views=[type(x).__name__ for x in old_handles];stage=env.sim.stage;edit_layer=stage.GetEditTarget().GetLayer()
    if not edit_layer.anonymous:raise RuntimeError('Proxy requires an anonymous instance layer')
    report=dict(schema='qawm-native-convex-tip-proxy-v1',definition_sha256=hashlib.sha256(definition_path.read_bytes()).hexdigest(),surface_error_bound_um=definition['surface_error_bound_um'],global_physics_qualified=False,source_USD_modified=False,old_views=original_views,stage_edit_layer=str(edit_layer.identifier),baseline_body_dynamic_properties_sha256=hashlib.sha256(json.dumps(serial_properties(before),sort_keys=True,separators=(',',':')).encode()).hexdigest(),body_mass_properties_before=serial_properties(before),tips=[])
    report['native_shape_readbacks_before']=shape_readbacks(old_handles[0])
    phase_callback('stopping_timeline_without_interactive_pause')
    previous_pause_guard=getattr(env.sim,'_disable_app_control_on_stop_handle',False)
    # Match installed SimulationContext.reset(): suppress only the interactive
    # STOP render loop while asset STOP invalidation still runs normally.
    env.sim._disable_app_control_on_stop_handle=True
    env.sim.stop()
    # Dispatch STOP invalidation before authoring; no physics advances while stopped.
    if not getattr(env,'_cpu_authoring_test',False):
        import omni.kit.app
        omni.kit.app.get_app().update()
    phase_callback('authoring_native_convex_proxy')
    for entry in definition['tips']:
        original=stage.GetPrimAtPath(entry['runtime_path']);mesh=UsdGeom.Mesh(original);points=mesh.GetPointsAttr().Get()
        if len(points)!=100:raise RuntimeError('Unexpected original Tip vertex topology')
        point_sha=hashlib.sha256(np.asarray(points,dtype=np.float32).tobytes()).hexdigest()
        if point_sha!=entry['original_points_float32_sha256']:raise RuntimeError('Tip source geometry changed')
        body=stage.GetPrimAtPath(entry['runtime_path'].rsplit('/',1)[0]);mass=UsdPhysics.MassAPI(body)
        complete=all(getattr(mass,name)().HasAuthoredValueOpinion() for name in ['GetMassAttr','GetCenterOfMassAttr','GetDiagonalInertiaAttr','GetPrincipalAxesAttr'])
        if not complete:raise RuntimeError('Baseline authored mass/COM/inertia incomplete; explicit pin requires separate audited mapping')
        collision=UsdPhysics.CollisionAPI(original);captured={a.GetName():a.Get() for a in original.GetAttributes() if a.GetName().startswith('physxCollision:')}
        binding=UsdShade.MaterialBindingAPI(original);material,relationship=binding.ComputeBoundMaterial('physics');valid_physics=bool(material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI))
        source_material=str(material.GetPath()) if valid_physics else None
        reverse_filters=[]
        for prim in stage.Traverse():
            relation=prim.GetRelationship('physics:filteredPairs')
            if relation and original.GetPath() in relation.GetTargets():reverse_filters.append(relation)
        group_membership=[]
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.CollisionGroup):
                collection=UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI();group_membership.append((collection,bool(collection.ComputeMembershipQuery().IsPathIncluded(original.GetPath()))))
        collision.GetCollisionEnabledAttr().Set(False)
        parent=UsdGeom.Xform.Define(stage,entry['runtime_path']+'/NativeConvexProxy');parent.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        paths=[]
        for slab in entry['slabs']:
            path=str(parent.GetPath())+'/slab%02d'%slab['station'];new=UsdGeom.Mesh.Define(stage,path);new.CreatePointsAttr([points[i] for i in slab['vertex_indices']]);new.CreateFaceVertexCountsAttr([3]*len(slab['faces']));new.CreateFaceVertexIndicesAttr([i for face in slab['faces'] for i in face]);new.CreateDoubleSidedAttr(False)
            new_prim=new.GetPrim();UsdPhysics.CollisionAPI.Apply(new_prim).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(new_prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull);PhysxSchema.PhysxCollisionAPI.Apply(new_prim)
            for attr_name,value in captured.items():
                source_attr=original.GetAttribute(attr_name);new_prim.CreateAttribute(attr_name,source_attr.GetTypeName()).Set(value)
            if valid_physics:UsdShade.MaterialBindingAPI.Apply(new_prim).Bind(material,materialPurpose='physics')
            for rel in original.GetRelationships():
                if rel.GetName() in ('physics:filteredPairs','physics:simulationOwner'):new_prim.CreateRelationship(rel.GetName()).SetTargets(rel.GetTargets())
            for relation in reverse_filters:relation.AddTarget(new.GetPath())
            memberships=[]
            for collection,included in group_membership:
                current=bool(collection.ComputeMembershipQuery().IsPathIncluded(new.GetPath()))
                if current!=included:
                    (collection.GetIncludesRel() if included else collection.GetExcludesRel()).AddTarget(new.GetPath())
                if bool(collection.ComputeMembershipQuery().IsPathIncluded(new.GetPath()))!=included:raise RuntimeError('Collision-group membership mismatch')
                memberships.append(dict(collection=str(collection.GetPrim().GetPath()),matches_original=included))
            resolved,_=UsdShade.MaterialBindingAPI(new_prim).ComputeBoundMaterial('physics');resolved_path=str(resolved.GetPath()) if resolved and resolved.GetPrim().HasAPI(UsdPhysics.MaterialAPI) else None
            if resolved_path!=source_material:raise RuntimeError('Proxy physics material mismatch')
            if float(new_prim.GetAttribute('physxCollision:contactOffset').Get())!=float(original.GetAttribute('physxCollision:contactOffset').Get()) or float(new_prim.GetAttribute('physxCollision:restOffset').Get())!=float(original.GetAttribute('physxCollision:restOffset').Get()):raise RuntimeError('Proxy collision offset mismatch')
            paths.append(path)
        report['tips'].append(dict(original_path=entry['runtime_path'],original_render_mesh_preserved=True,original_collision_enabled=False,proxy_paths=paths,shape_count=len(paths),physics_material=source_material,shader_not_rebound_as_physics=True,reverse_filtered_pairs_relations=len(reverse_filters),authored_mass_properties_already_complete=True,body_properties_authored_or_overwritten=False,contact_offset_m=env.cfg.contact_offset_m,rest_offset_m=0.,collision_groups=len(group_membership)))
    phase_callback('rebuilding_PhysX_asset_and_contact_views')
    env.sim.reset();env.sim._disable_app_control_on_stop_handle=previous_pause_guard;env.robot.update(env.cfg.dt);env.ball.update(env.cfg.dt)
    if env.robot.root_physx_view is old_handles[0] or env.ball.root_physx_view is old_handles[1]:raise RuntimeError('Asset PhysX handles were not rebuilt after timeline reset')
    from isaacsim.core.simulation_manager import SimulationManager
    view=SimulationManager.get_physics_sim_view();env.ball_table_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=[env.support_contact_path],max_contact_data_count=64);env.ball_finger_contacts=view.create_rigid_contact_view(env.object_prim_path,filter_patterns=['/World/Robot/panda_leftfinger','/World/Robot/panda_rightfinger'],max_contact_data_count=256)
    phase_callback('verifying_runtime_mass_COM_inertia_drives')
    after=runtime_properties(env);assert_same_properties(before,after);report.update(body_mass_properties_after=serial_properties(after),runtime_mass_COM_inertia_drives_exactly_equal=True,handles_rebuilt=True,tip_convex_shape_count=48,finger_contact_buffer_capacity=256,table_contact_buffer_capacity=64,interactive_stop_callback_suppressed_only_during_rebuild=True)
    report['native_shape_readbacks_after']=shape_readbacks(env.robot.root_physx_view)
    stable={k:v for k,v in report.items() if k not in ['stage_edit_layer','old_views','body_mass_properties_before','body_mass_properties_after']};report['geometry_condition_sha256']=hashlib.sha256(json.dumps(stable,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    output.write_text(json.dumps(report,indent=2));env.native_tip_proxy_audit=report
    base_diagnostics=env.diagnostics
    def diagnostics():
        result=base_diagnostics();result['native_tip_proxy']=dict(geometry_condition_sha256=report['geometry_condition_sha256'],tip_convex_shape_count=48,mass_COM_inertia_drives_preserved=True,finger_contact_buffer_capacity=256)
        result['needle_collision_audit']=[dict(row,collision_enabled=not row['path'].endswith('MiniNeedleTip'),collision_role='disabled_original_SDF' if row['path'].endswith('MiniNeedleTip') else 'retained_original_shaft') for row in result['needle_collision_audit']]+[dict(path=path,resolution=None,contact_offset_m=env.cfg.contact_offset_m,rest_offset_m=0.,collision_enabled=True,collision_role='native_convex_tip_slab') for tip in report['tips'] for path in tip['proxy_paths']]
        return result
    env.diagnostics=diagnostics
    return report

def check_contact_buffers(env):
    result=[]
    for name,view,capacity in [('finger',env.ball_finger_contacts,256),('support',env.ball_table_contacts,64)]:
        force,_,_,_,counts,starts=view.get_contact_data(env.cfg.dt);count=counts.detach().cpu().numpy();begin=starts.detach().cpu().numpy();total=int(count.sum());valid=bool(np.all(count>=0) and np.all(begin>=0) and np.all(begin+count<=len(force)) and total<capacity)
        row=dict(view=name,capacity=capacity,reported_contacts=total,allocated_contact_rows=len(force),overflow_or_saturation=not valid);result.append(row)
        if not valid:raise RuntimeError('Native contact-buffer overflow/saturation: '+json.dumps(row))
    return result
