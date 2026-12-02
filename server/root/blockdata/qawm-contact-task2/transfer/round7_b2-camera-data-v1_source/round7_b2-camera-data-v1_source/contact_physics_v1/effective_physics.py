"""Read-only effective solver audit; diagnostic truth never enters observations."""
from pathlib import Path
import json,time,hashlib


def _json(value):
    if value is None or isinstance(value,(str,bool,int,float)):return value
    if hasattr(value,'detach'):value=value.detach().cpu()
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,(list,tuple)):return [_json(x) for x in value]
    if isinstance(value,dict):return {str(k):_json(v) for k,v in value.items()}
    return str(value)



def explicit_unavailable_readbacks(report):
    """Keep absent tensor measurements as null, with provenance and reason."""
    expected=['get_solver_position_iteration_counts','get_solver_velocity_iteration_counts','get_solver_iteration_counts']
    for name,entry in report['tensor_view_readback'].items():
        reasons=entry.setdefault('unavailable_reasons',{})
        for getter in expected:
            value=entry['readbacks'].get(getter)
            if isinstance(value,dict) and 'unavailable' in value:
                reasons[getter]=value['unavailable'];value=None
            if value is None:
                entry['readbacks'][getter]=None
                reasons.setdefault(getter,'Not exposed by installed '+entry['view_type'] if getter not in entry['available_iteration_methods'] else 'No runtime value captured')
    report['audit_scope']='Read-only cfg, resolved USD and available tensor readbacks. Actor counts are requested lower bounds; scene min/max constrain islands. No independent per-actor maximum or actual island schedule is exposed.'
    return report



def effective_settings_payload(report):
    """Stable configuration identity, without capture times or error wording."""
    def usd_rows(rows):
        return [{'path':row['path'],'attributes':{name:_json(value) for name,value in sorted(row.get('attributes',{}).items()) if 'solver' in name.lower() or 'iteration' in name.lower()}} for row in sorted(rows,key=lambda row:row['path'])]
    tensors={}
    for name,entry in sorted(report.get('tensor_view_readback',{}).items()):
        values={getter:_json(value) for getter,value in sorted(entry.get('readbacks',{}).items()) if value is not None and not (isinstance(value,dict) and 'unavailable' in value)}
        tensors[name]=values
    return {'fingerprint_schema':'qawm-effective-settings-v1','schema':report.get('schema'),'physics_dt_s':report.get('physics_dt_s'),'physics_hz':report.get('physics_hz'),'configured_scene':_json(report.get('configured_scene',{})),'usd_scene':usd_rows(report.get('usd_scene',[])),'usd_rigid_bodies':usd_rows(report.get('usd_rigid_bodies',[])),'usd_articulations':usd_rows(report.get('usd_articulations',[])),'available_tensor_readbacks':tensors}


def effective_settings_sha256(report):
    payload=effective_settings_payload(report)
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def effective_physics(env):
    cfg=env.sim.cfg.physx
    names=['solver_type','min_position_iteration_count','max_position_iteration_count','min_velocity_iteration_count','max_velocity_iteration_count','enable_external_forces_every_iteration','solve_articulation_contact_last']
    result={'schema':'qawm-effective-physics-audit-v1','captured_epoch':time.time(),'diagnostic_only':True,'never_policy_input':True,'physics_dt_s':float(env.sim.cfg.dt),'physics_hz':env.cfg.physics_hz,'configured_scene':{n:_json(getattr(cfg,n,None)) for n in names},'usd_scene':[],'usd_rigid_bodies':[],'usd_articulations':[],'tensor_view_readback':{},'semantics':'Actor iteration counts are requested lower bounds, not independent actor min/max ranges. Scene min/max clamp the per-island maximum; actual solver-island iteration schedules are not exposed by this audit.'}
    from pxr import UsdPhysics,PhysxSchema
    for prim in env.sim.stage.Traverse():
        path=str(prim.GetPath())
        scene=prim.GetTypeName()=='PhysicsScene' or prim.HasAPI(PhysxSchema.PhysxSceneAPI)
        relevant=path.startswith('/World/Cube') or path.startswith('/World/Robot')
        if not (scene or relevant):continue
        schemas=list(prim.GetAppliedSchemas())
        rigid=prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
        articulation=prim.HasAPI(PhysxSchema.PhysxArticulationAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        if not (scene or rigid or articulation):continue
        attributes={a.GetName():_json(a.Get()) for a in prim.GetAttributes() if 'solver' in a.GetName().lower() or 'iteration' in a.GetName().lower()}
        info={'path':path,'schemas':schemas,'attributes':attributes}
        if scene:result['usd_scene'].append(info)
        if rigid:result['usd_rigid_bodies'].append(info)
        if articulation:result['usd_articulations'].append(info)
    getters=['get_solver_position_iteration_counts','get_solver_velocity_iteration_counts','get_solver_iteration_counts']
    for name,asset in [('cube',env.ball),('robot_articulation',env.robot)]:
        view=asset.root_physx_view
        entry={'view_type':type(view).__name__,'available_iteration_methods':[n for n in dir(view) if 'iteration' in n.lower()],'readbacks':{}}
        for getter in getters:
            if not hasattr(view,getter):continue
            try:entry['readbacks'][getter]=_json(getattr(view,getter)())
            except Exception as exc:entry['readbacks'][getter]={'unavailable':type(exc).__name__+': '+str(exc)}
        result['tensor_view_readback'][name]=entry
    # Root USD and configured scene values are retained independently; do not substitute expectations for missing runtime fields.
    result['audit_complete']=bool(result['usd_scene'] and result['usd_rigid_bodies'] and result['usd_articulations'])
    result=explicit_unavailable_readbacks(result)
    result['effective_settings_sha256']=effective_settings_sha256(result)
    return result


def save_effective_physics(env,output):
    report=effective_physics(env)
    Path(output).write_text(json.dumps(report,indent=2))
    return report
