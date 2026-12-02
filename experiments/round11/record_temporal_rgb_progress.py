"""Record actual evidence for the current RGB-geometry repair and handoff."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex

from transfer_public_targets import connection,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        def optional(rel):
            try:return read(s,R+'/'+rel)
            except IOError:return None
        replay=optional('temporal-RGB-geometry-candidate-v2/RESULT.json')
        tests=optional('temporal-RGB-geometry-candidate-v2/MEASUREMENT_TESTS.json')
        raw=optional('H5-complete-visual-replay-v1/RESULT.json')
        old=optional('intermediate-M0-H5-native-v23-r2-memory-safe/seed202610901/status.json')
        trial='intermediate-M0-H5-complete-native-v24-temporal-RGB'
        artifact=dict(schema='qawm-current-RGB-tracking-development-repair-v2',
            recorded_local=datetime.datetime.now().astimezone().isoformat(),
            previous_native_attempt=old,
            fixed_H5_milestone_phase_updates=dict(grounding=5000,H1=100,H5=100,H10=0),
            checkpoint_sha256=replay['checkpoint_sha256'],
            raw_neural_valid_frames=raw['object_fresh_valid_frames'],
            current_RGB_refined_valid_frames=replay['fresh_valid_frames'],
            inspected_frames=replay['frames'],
            original_stereo_reprojection_limit_px=3,
            current_RGB_measurement_tests=tests,
            tracking_source_sha256=replay['source_sha256'],
            additional_training_updates_on_development_frames=0,
            simulator_truth_inputs_or_labels_added=False,
            development_replay_training_authorized=False,
            architecture_parameter_count=1098888,
            physical_world_model_or_planner_removed=False,
            numerical_qualification=optional('adaptive-predictor-H5-complete-v2-r2/status.json'),
            numerical_owner=optional('adaptive-predictor-H5-complete-v2-r2/queue-status.json'),
            next_native_owner=optional(trial+'/OWNER.json'),
            next_native_status=optional(trial+'/seed202610902/status.json'),
            final_teacher_observer_handoff=(json.loads((HERE/'TEMPORAL_TEACHER_WATCHER_V10_DEPLOY.json').read_text(encoding='utf-8'))
                if (HERE/'TEMPORAL_TEACHER_WATCHER_V10_DEPLOY.json').exists() else None),
            formal_NN_training_and_QAT_unchanged=True,formal_QAT_uses_actual_completed_M0=True,
            formal_Task2_success_rate=None,
            formal_admission='Not yet admitted; this is a fixed-milestone development repair. Match this observation estimator across variants before independent formal testing.',
            failed_binding_preflight_preserved=R+'/adaptive-predictor-H5-complete-v2',
            disclosure='The first PNG diagnostics clipped uint8 values as if normalized; only preview images were affected. Actual stored RGB and model encoding were unchanged; corrected previews retain original0-255 bytes.')
        (HERE/'TEMPORAL_RGB_NATIVE_PROGRESS_20261102.json').write_text(json.dumps(artifact,indent=2),encoding='utf-8')
        target=P+'/Mini/doc/experiment_20261102_temporal_RGB_native_pipeline.json'
        with s.open(target,'w') as out:out.write(json.dumps(artifact,indent=2)+'\n')
        heading='### 2 November 2026: current RGB tracking repair and fixed H5 milestone native handoff'
        paragraph=(heading+'\n\n'
            'The previous intermediate full-model native attempt executed17 controls and then stopped on an actual visual geometry failure; no complete Task2 success was observed. '
            'The predefined H5-completion checkpoint has5000 grounding,100 H1,100 H5 and0 H10 updates; it is not the completed formal teacher. '
            'On18 retained DEVELOPMENT RGB frames, raw neural triangulation passed14 frames, while measured per-camera temporal RGB tracking passed18 frames under the same3-pixel stereo, positive-depth, parallax, conditioning and learned-visibility gates. '
            'A valid global optical-flow measurement may complement the current wrist CNN measurement; both cameras still enter stereo. The tracker never sets a3D pose or confidence/validity flag. '
            'Known image translations were recovered with maximum error0.000372pixels; blank-current-image and invisible-view tests rejected tracking and preserved neural coordinates. '
            'All1,098,888 model parameters, GRU, graph, physical transition, residual and final constraints remain present. No development image became a training example and no simulator pose/contact label was added. '
            'The next frozen development reset is202610902. Numerical calibration on the completed-H5 weights precedes a new bounded native attempt; if no faster integration candidate qualifies, use the original0.5ms solver. '
            'M0/A2 H10, the queued A1/A3 joint ablations and completed-teacher QAT handoff continue independently. These records are development evidence, not formal SR. '
            'See experiment_20261102_temporal_RGB_native_pipeline.json for source/checkpoint hashes and actual statuses.\n')
        code='''from pathlib import Path
p=Path(%r);heading=%r;text=%r
old=p.read_text()
if heading not in old:
 with p.open('a') as f:f.write(chr(10)+text)
print('journal_updated')
'''%(P+'/Mini/doc/past_experiment.md',heading,paragraph)
        print(execute(c,'python3 -c '+shlex.quote(code)).strip())
        print(json.dumps(dict(raw_valid=raw['object_fresh_valid_frames'],tracked_valid=replay['fresh_valid_frames'],
            tracking_tests=tests['phase'],native_owner=(artifact['next_native_owner'] or {}).get('phase'),
            native_actions=(artifact['next_native_status'] or {}).get('executed_controls'),formal_SR=None)))
    finally:s.close();c.close()


if __name__=='__main__':main()
