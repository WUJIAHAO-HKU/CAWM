"""Version the original-contact recorder into the completed-teacher handoff.

This builds source only. Actual contact coverage is recorded separately from
source construction; it never edits checkpoint update counts.
"""
from pathlib import Path

HERE=Path(__file__).resolve().parent
for stem in ['native_implementation_patch','bind_completed_native',
             'completed_teacher_numerical_preflight','transfer_completed_native']:
    original=(HERE/(stem+'_v12.py')).read_text(encoding='utf-8')
    revised=original.replace('V12','V13').replace('v12','v13')
    if stem in ['native_implementation_patch','bind_completed_native','transfer_completed_native']:
        revised=revised.replace('buffered_native_geometry_qa','buffered_native_geometry_qa_v2')
    if stem=='bind_completed_native':
        revised=revised.replace("assert admission['actual_native_executed_prefix_controls']>=2",
            "assert admission['actual_native_executed_prefix_controls']>=2\n"
            "assert admission['authoritative_original_contact_reference_frames']>=0\n"
            "assert admission['captured_contact_equivalence_claimed'] is False")
        revised=revised.replace('physics_hz=4000,all400_states_retained=True,live_reference_shadow_checks_required=True)',
            "physics_hz=4000,all400_states_retained=True,live_reference_shadow_checks_required=True,\n"
            "        contact_positive_frames='original_actual_live_reference_geometry_and_contact_snapshot',\n"
            "        captured_contact_buffers_are_not_authoritative_on_reference_frames=True)")
    compile(revised,stem+'_v13.py','exec')
    (HERE/(stem+'_v13.py')).write_text(revised,encoding='utf-8')
print('Version13 source prepared; no owner replaced and no GPU work launched.')
