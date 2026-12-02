"""Bind a genuinely exercised normal-graph engine and full MPPI agreement."""
import hashlib
import json
from pathlib import Path
import time

from transfer_public_targets import connection, mkdir, read
from transfer_completed_native import copy

HERE = Path(__file__).resolve().parent
A = '/opt/qawm-contact/round11'
R = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
DEST = R+'/normal-projection-graph-candidate-v6-import-context'


def main():
    a = connection('10.103.9.37', 50791)
    d = connection('219.223.181.7', 25118)
    s, t = a.open_sftp(), d.open_sftp()
    try:
        root = A+'/exact-native-and-stable-loss-v1/full-MPPI'
        activation = read(s, root+'/ACTIVATION_PROOF.json')
        agreement = read(s, root+'/FULL_MPPI_AGREEMENT.json')
        if (not activation['accepted'] or activation['normal_projection_graph_calls'] <= 0
            or activation['completed_plan_graph_counts'][0] != 0
            or activation['completed_plan_graph_counts'][1] <= 0
            or not all(v['accepted'] for v in activation['actual_signature_checks'].values())
            or agreement['phase'] != 'accepted' or agreement['max_action_difference'] != 0
            or not agreement['candidate_and_mean_feasibility_equal']):
            raise RuntimeError('Actual engine activation and full-plan equivalence required')
        try:
            t.stat(DEST)
        except IOError:
            pass
        else:
            raise RuntimeError('Preserve an existing immutable native candidate')
        sources = {}
        for name in ['normal_projection_graph_candidate.py', 'raw_graph_ad.py', 'cuda_graph_kernel.py',
                     'normal_projection_history_candidate.py', 'normal_feasibility.py']:
            path = A+'/canonical-runtime-v17-exact-normal-graph/'+name
            try:
                s.stat(path)
            except IOError:
                path = A+'/integrated-release-v7-margin2/'+name
            sources[name] = copy(s, t, path, DEST+'/source/'+name)
        manifest = json.dumps(dict(files=sources), indent=2)+'\n'
        with t.open(DEST+'/source/SOURCE_MANIFEST.json', 'w') as f:
            f.write(manifest)
        proofs = {}
        for name in ['ACTIVATION_PROOF.json', 'FULL_MPPI_AGREEMENT.json']:
            digest = copy(s, t, root+'/'+name, DEST+'/proof/'+name)
            proofs[name] = dict(path=DEST+'/proof/'+name, sha256=digest)
        old = HERE/'NATIVE_EXACT_EXECUTOR_ADMISSION.json'
        archive = HERE/'NATIVE_EXACT_EXECUTOR_ADMISSION.before_active_v17.json'
        if old.exists() and not archive.exists():
            archive.write_bytes(old.read_bytes())
        admission = dict(schema='qawm-exact-inference-executor-admission-v2',
            source=dict(path=DEST+'/source', manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest()),
            activation_proof=proofs['ACTIVATION_PROOF.json'], full_MPPI_proof=proofs['FULL_MPPI_AGREEMENT.json'],
            normal_projection_graph_activated=True,
            observed_normal_graph_calls=activation['normal_projection_graph_calls'],
            reference_completed_graph_calls=activation['completed_plan_graph_counts'][0],
            full_plan_action_difference=0., proof_hardware='A100-SXM4-80GB; untimed execution-conversion check',
            no_standalone_native_latency_claim=True,
            observed_checkpoint_scope='Fixed H1-complete full architecture development input; not a complete H5/H10 teacher',
            each_completed_teacher_requires_new_actual_input_full_MPPI_check=True,
            inference_executor_only=True, no_formal_SR_claim=True, epoch=time.time())
        raw = json.dumps(admission, indent=2)+'\n'
        old.write_text(raw, encoding='utf-8')
        with t.open(R+'/operations/NATIVE_EXACT_EXECUTOR_ADMISSION.json', 'w') as f:
            f.write(raw)
        print(json.dumps(dict(phase='actual_active_engine_admitted_for_future_first_input_native_check',
            source=admission['source'], normal_graph_calls=activation['normal_projection_graph_calls'],
            full_plan_action_difference=0, native_success_claimed=False)), flush=True)
    finally:
        s.close()
        t.close()
        a.close()
        d.close()


if __name__ == '__main__':
    main()
