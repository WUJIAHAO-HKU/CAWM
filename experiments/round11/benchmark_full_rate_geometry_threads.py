"""Measure unchanged isolated full-rate QA on retained actual physical states.

Private simulator records stay inside this isolated CPU profiler. They are
never policy observations, learning labels or new task-success evidence.
"""
from pathlib import Path
import importlib.util,json,sys,time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
trial=R/'intermediate-M0-H5-complete-native-v27-observable-MPPI'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
source=Path(plan['native_scene']['path'])/'source/contact_physics_v1'
spec=importlib.util.spec_from_file_location('contact_physics_v1',source/'__init__.py',submodule_search_locations=[str(source)])
pkg=importlib.util.module_from_spec(spec);sys.modules['contact_physics_v1']=pkg;spec.loader.exec_module(pkg)
import numpy as np
import torch
from threadpoolctl import threadpool_limits,threadpool_info
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from contact_physics_v1.operating_envelope import _rotation
from contact_physics_v1.exploration_curricula import triangle_box_audit
import cad_needle_physics
cad=json.loads(Path(plan['declared_robot_CAD']['path']).read_text())
model=cad_needle_physics.CADNeedleCubePhysics(NativeCubeModelConfig(cube_half_side_m=25e-6),plan['declared_robot_CAD']['path'])
trace=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI/seed202610902/native/202610902/private-full-rate-QA.jsonl'
indices={0,399,7199,14399};rows=[]
with trace.open() as f:
    for i,line in enumerate(f):
        if i in indices:rows.append((i,json.loads(line)['after']))
        if i>=max(indices):break
assert len(rows)==4

def geometry(row):
    raw=row['actual_post_state_for_completed_calls'];p=np.asarray(raw['object_position_m']);q=np.asarray(raw['object_quaternion_wxyz'])
    origins=np.asarray(raw['finger_body_positions_m']);quats=np.asarray(raw['finger_body_quaternions_wxyz'])
    rot=np.stack([_rotation(x) for x in quats]);tips=np.stack([origins[i]+rot[i]@model.cad.datums[i] for i in range(2)])
    state=SimpleNamespace(object_position_m=torch.tensor(p[None],dtype=torch.float64),object_quaternion_wxyz=torch.tensor(q[None],dtype=torch.float64),
        finger_tip_m=torch.tensor(tips[None],dtype=torch.float64),finger_rotation_m=torch.tensor(rot[None],dtype=torch.float64))
    with torch.no_grad():gap,_,_=model._finger_contact(state)
    original=[];Rq=_rotation(q)
    for mesh in cad['colliders']:
        finger=0 if mesh['body_path'].endswith('panda_leftfinger') else 1
        v=np.asarray(mesh['local_vertices_m'])@rot[finger].T+origins[finger];local=(v-p)@Rq
        result=triangle_box_audit(local[np.asarray(mesh['triangles'])]*1e6,25.)
        original.append(dict(clear=result['clear'],intersecting_triangles=result['intersecting_triangles'],center_inside=result['object_center_inside_collider']))
    assert np.allclose(gap.numpy()[0],row['actual_outer_CAD_gap_m'],rtol=0,atol=1e-10)
    assert all(all(now[k]==old[k] for k in now) for now,old in zip(original,row['original_mesh_surface_intersection']))
    return gap.numpy().copy(),original

default=torch.get_num_threads();results=[];reference=None
for threads in dict.fromkeys([default,1,2,4]):
    torch.set_num_threads(threads)
    with threadpool_limits(limits=1 if threads<=4 else threads):
        geometry(rows[0][1]);costs=[];values=[]
        for _,row in rows:
            start=time.perf_counter();values.append(geometry(row));costs.append(time.perf_counter()-start)
        if reference is None:reference=values
        equal=all(np.array_equal(a[0],b[0]) and a[1]==b[1] for a,b in zip(reference,values))
        results.append(dict(torch_threads=threads,BLAS_threads=1 if threads<=4 else threads,seconds_per_actual_tick=costs,
            mean_seconds_per_tick=float(np.mean(costs)),max_seconds_per_tick=max(costs),output_bitwise_equal=equal,
            replay_matches_retained_actual_geometry=True,threadpools=threadpool_info()))
        out=dict(phase='running_CPU_geometry_thread_sweep',results=results,trace_indices=sorted(indices),
            standalone_policy_latency=False,simulator_physics_or_control_rate_changed=False,training_uses_private_data=False)
        (ROOT/'RESULT.json').write_text(json.dumps(out,indent=2))
best=min((v for v in results if v['output_bitwise_equal']),key=lambda x:x['mean_seconds_per_tick'])
out.update(phase='complete_CPU_geometry_thread_sweep',selected_cpu_threads=best['torch_threads'],
    selected_BLAS_threads=best['BLAS_threads'],local_geometry_speedup=results[0]['mean_seconds_per_tick']/best['mean_seconds_per_tick'],
    whole_native_control_speedup_measured=False)
(ROOT/'RESULT.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='results'}))
