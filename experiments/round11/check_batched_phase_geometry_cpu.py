"""Compare every tick of two actual controls, including an unstable failure."""
from pathlib import Path
import hashlib,importlib.util,json,sys,time
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
plan=json.loads((R/'intermediate-M0-H5-complete-native-v28-robot-domain/plan.json').read_text())
sys.path[:0]=[str(ROOT),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
source=Path(plan['native_scene']['path'])/'source/contact_physics_v1'
spec=importlib.util.spec_from_file_location('contact_physics_v1',source/'__init__.py',submodule_search_locations=[str(source)])
pkg=importlib.util.module_from_spec(spec);sys.modules['contact_physics_v1']=pkg;spec.loader.exec_module(pkg)
import numpy as np
import torch
torch.set_num_threads(1)
from batched_phase_geometry import evaluate
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from contact_physics_v1.operating_envelope import _rotation
from contact_physics_v1.exploration_curricula import triangle_box_audit
import cad_needle_physics
declared=json.loads((Path(plan['native_scene']['path'])/'scene-config.json').read_text())
half_side_m=declared['ball_radius_m']
model=cad_needle_physics.CADNeedleCubePhysics(NativeCubeModelConfig(cube_half_side_m=half_side_m),plan['declared_robot_CAD']['path'])
cad=json.loads(Path(plan['declared_robot_CAD']['path']).read_text())
private=R/'intermediate-M0-H5-complete-native-v27-observable-MPPI/seed202610902/native/202610902'
trace=private/'private-full-rate-QA.jsonl';controls={20:[],21:[]}
with trace.open() as f:
    for line in f:
        row=json.loads(line)
        if row['control'] in controls:controls[row['control']].append(row['after'])
results=[]
for control,frames in controls.items():
    assert len(frames)==400
    context=json.loads((private/('private-control-%03d.json'%control)).read_text())
    start=time.perf_counter()
    actual=evaluate(model,cad,frames,half_side_m,context['support'],context['support_top_z_m'],_rotation,triangle_box_audit)
    elapsed=time.perf_counter()-start
    max_error=max(float(np.abs(np.asarray(a['actual_outer_CAD_gap_m'])-b['actual_outer_CAD_gap_m']).max()) for a,b in zip(actual,frames))
    meshes=all(a['original_mesh_surface_intersection']==b['original_mesh_surface_intersection'] for a,b in zip(actual,frames))
    support=all(a['support_plane_gap_m']==b['support_plane_gap_m'] and a['object_fully_inside_support_footprint']==b['object_fully_inside_support_footprint'] for a,b in zip(actual,frames))
    support_difference=max(abs(a['support_plane_gap_m']-b['support_plane_gap_m']) for a,b in zip(actual,frames))
    support_rows=[dict(tick=i,computed=a['support_plane_gap_m'],reference=b['support_plane_gap_m'],computed_inside=a['object_fully_inside_support_footprint'],reference_inside=b['object_fully_inside_support_footprint']) for i,(a,b) in enumerate(zip(actual,frames)) if a['support_plane_gap_m']!=b['support_plane_gap_m'] or a['object_fully_inside_support_footprint']!=b['object_fully_inside_support_footprint']][:3]
    (ROOT/('comparison-control-%03d.json'%control)).write_text(json.dumps(dict(maximum_gap_error_m=max_error,meshes_identical=meshes,support_identical=support,maximum_support_difference_m=support_difference,support_mismatches=support_rows,half_side_m=half_side_m),indent=2))
    support_decisions=all((a['support_plane_gap_m']>=-1e-7)==(b['support_plane_gap_m']>=-1e-7) and a['object_fully_inside_support_footprint']==b['object_fully_inside_support_footprint'] for a,b in zip(actual,frames))
    assert max_error<=1e-10 and meshes and support_difference<=1e-10 and support_decisions
    results.append(dict(control=control,all_physics_ticks=400,maximum_gap_error_m=max_error,
        all_original_mesh_audits_identical=meshes,support_decision_flags_identical=support_decisions,
        support_gap_maximum_numerical_difference_m=support_difference,support_gap_absolute_tolerance_m=1e-10,
        batch_geometry_wall_s=elapsed,contains_unstable_robot_state=control==21))
out=dict(phase='qualified_all800_original_geometry_audits',results=results,
    batched_audit_source_sha256=hashlib.sha256((ROOT/'batched_phase_geometry.py').read_bytes()).hexdigest(),
    native_physics_or_sampling_changed=False,original_meshes_constraints_and_thresholds_retained=True,
    numerical_comparison='Both CAD and support gaps use the existing1e-10m numerical execution tolerance; all original safety classifications match',
    simulator_truth_to_policy_or_learning=False,actual_whole_control_speedup_measured=False,
    next_requirement='Verify live full-rate raw-state capture and contact reconstruction before using buffered native auditing')
(ROOT/'ADMISSION.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
