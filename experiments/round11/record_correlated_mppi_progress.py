"""Persist the actual development optimizer change and resource allocation."""
from pathlib import Path
import datetime
import json
import shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        def optional(path):
            try:return read(s,R+'/'+path)
            except IOError:return None
        value=dict(schema='qawm-AR1-proposal-development-progress-v1',
            date=datetime.datetime.now().astimezone().isoformat(),
            probability_tests=optional('correlated-MPPI-candidate-v1/PROBABILITY_TESTS.json'),
            original_loop_equivalence_tests=optional('correlated-MPPI-candidate-v1/LOOP_EQUIVALENCE_TESTS.json'),
            previous_actual_public_prefix=optional('native-v24-public-progress-v1/RESULT.json'),
            predecessor_current_status=optional('intermediate-M0-H5-complete-native-v24-temporal-RGB/seed202610902/status.json'),
            next_owner=optional('intermediate-M0-H5-complete-native-v25-AR1-MPPI/OWNER.json'),
            next_status=optional('intermediate-M0-H5-complete-native-v25-AR1-MPPI/seed202610902/status.json'),
            first_actual_next_MPPI_agreement=optional('intermediate-M0-H5-complete-native-v25-AR1-MPPI/FIRST_EXECUTOR_AGREEMENT.json'),
            actual_complete_teacher_priority_unchanged=True,formal_NN_training_QAT_unchanged=True,
            full_learned_model_parameters=1098888,physical_constraints_removed=False,
            arbitrary_task_action_templates=False,simulator_truth_input_or_training_labels_added=False,
            formal_Task2_success_rate=None,
            development_schedule='Retain32 controls of the IID intermediate-weight pilot or its earlier natural failure, preserve the prefix as resource-limited rather than formal SR; then fresh paired reset202610902 with AR1 proposals, same16 candidates and full300-control task endpoint. Actual completed M0 has priority over either pilot.')
        raw=json.dumps(value,indent=2)+'\n'
        (HERE/'CORRELATED_MPPI_PROGRESS_20261102.json').write_text(raw,encoding='utf-8')
        with s.open(P+'/Mini/doc/experiment_20261102_correlated_MPPI.json','w') as out:out.write(raw)
        heading='### 2 November 2026: full-rank correlated MPPI proposal candidate'
        note=(heading+'\n\n'
            'A CPU-only replay of the first five actually executed controls estimated the gripper-center to object distance as88.10um initially and86.33um after five controls. No grasp was established. '
            'A development optimizer candidate introduces stationary AR(1) action perturbations withrho0.8, retaining16 candidates,5 action dimensions, marginal noise0.35, learned reward, all physical predictions/constraints and returned-mean re-evaluation. '
            'The likelihood-ratio correction uses the matching AR(1) covariance. Empirical covariance error was0.000896; normalized importance weights matched explicit multivariate Gaussian densities within8.51e-17. '
            'At rho0, all actions, scores, candidate weights, warm sequences and returned means matched the original actual MPPI code bitwise in synthetic predictor tests atH1/H5/H10 and two optimizer iterations. These are algorithm checks, not model success or speed measurements. '
            'A separate native owner is queued after a32-control resource allowance for the IID DEVELOPMENT pilot, or its earlier natural termination. Any cut-off prefix is preserved as resource-limited and excluded from formal SR. The successor runs a fresh paired development reset with the same completed-H5 weights, RGB tracker and numerical model, keeping the full300-control task endpoint. '
            'Both pilots yield when the actual completed M0 teacher arrives. The real full-model first-input executor comparison remains mandatory for the successor; no new sampling method has yet been admitted to formal evaluation. '
            'M0/A2 training and full-teacher QAT remain unchanged. See experiment_20261102_correlated_MPPI.json.\n')
        code='''from pathlib import Path
p=Path(%r);heading=%r;note=%r
if heading not in p.read_text():
 with p.open('a') as f:f.write(chr(10)+note)
print('experiment_record_saved')
'''%(P+'/Mini/doc/past_experiment.md',heading,note)
        print(execute(c,'python3 -c '+shlex.quote(code)).strip())
        print(json.dumps(dict(next_owner=(value['next_owner'] or {}).get('phase'),
            previous_controls=(value['predecessor_current_status'] or {}).get('executed_controls'),formal_SR=None)))
    finally:s.close();c.close()


if __name__=='__main__':main()
