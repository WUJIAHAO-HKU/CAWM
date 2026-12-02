"""Admission for the user's frozen-current checkpoint study; no model changes."""
import json

def validate(plan,verify_file,fixed_budget):
    if plan['budget']!=fixed_budget:raise RuntimeError('Registered planning budget changed')
    contract=json.loads(verify_file(plan['fixed10_campaign_contract']).read_text())
    training=json.loads(verify_file(plan['uniform_training_protocol']).read_text())
    freeze=json.loads(verify_file(plan['user_frozen_current_checkpoint_contract']).read_text())
    receipt=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    if contract['schema']!='qawm-frozen-current-M0-independent-evaluation-v199':raise RuntimeError('Wrong independent-test protocol')
    if training['schema']!='qawm-uniform-rigid-position600-v182':raise RuntimeError('Original training recipe differs')
    if plan['variant']!='M0' or receipt['variant_id']!='M0':raise RuntimeError('Main-model checkpoint required')
    actual=receipt['actual_phase_updates']
    if actual!=contract['frozen_phase_updates'] or actual!=freeze['actual_phase_updates']:raise RuntimeError('Actual frozen training counters differ')
    if actual!={'grounding':0,'H1':200,'H5':200,'H10':120}:raise RuntimeError('Unexpected frozen520 checkpoint')
    if receipt['logical_parameters']!=1098888:raise RuntimeError('Full architecture inventory differs')
    if receipt['training_episodes']!=10 or receipt['snapshot_sha256']!=contract['snapshot_sha256']:raise RuntimeError('Training dataset differs')
    if receipt['training_protocol_sha256']!=plan['uniform_training_protocol']['sha256']:raise RuntimeError('Unbound training recipe')
    if receipt['position_solver']!=training['position_solver']:raise RuntimeError('Training physical source differs')
    if receipt['checkpoint_sha256']!=plan['checkpoint']['sha256'] or plan['checkpoint']['sha256']!=freeze['checkpoint']['sha256']:raise RuntimeError('Frozen weights differ')
    if plan['split']!='final_test' or plan['episode_seeds']!=contract['test_seeds']:raise RuntimeError('Use the preregistered fresh32 cohort')
    if not receipt['user_stopped_training'] or not receipt['selected_before_fresh_test']:raise RuntimeError('Checkpoint selection not frozen')
    if receipt['final_all600'] or plan['full_training_curriculum_completed']:raise RuntimeError('Do not label520 as completed600 training')
    if receipt['world_optimizer_steps']<sum(actual.values()):raise RuntimeError('Optimizer counters differ')
    return dict(scope='frozen_current_independent_evaluation_v199',decision='allow_attempt',
        logical_parameters=receipt['logical_parameters'],actual_phase_updates=actual,
        actual_model_counters={'world_optimizer_steps':receipt['world_optimizer_steps']},
        global_qualification_flags=receipt['global_qualification_flags'],known_development_accuracy=None,
        completed_training_budget=False,user_selected_frozen_checkpoint=True,independent_test_registered=True,
        formal_qualification=False,formal_SR=None,variant_id='M0',prediction_mode='hybrid',
        fixed10_small_data_study=True,registered_repaired_experiment=True,position_solver=training['position_solver'])
