"""Copy/adapt this hook into the ACTUAL Task 1 evaluator. Not an evaluator itself.

The evaluator owns the checkpoint, inference and actual action dispatch.
Call after dispatch and OUTSIDE its CUDA-synchronized latency region.
Select exactly one environment from vectorized batches BEFORE calling this hook.
"""
import numpy as np
from task1_visualize import InferenceRecorder, plain, hash_file
from recording_helpers import contact_belief, candidate_rollout, matched_precision_probe

def make_recorder(run_directory, checkpoint_path, run_id):
    return InferenceRecorder(run_directory, {
        'run_id':run_id,
        'data_origin':'model_inference',
        'checkpoint_sha256':hash_file(checkpoint_path),
        'model_name':'QAWM-Contact',
        # Adjust these descriptions to match the evaluator's actual measurements.
        'latency_ms_scope':'CUDA-synchronized policy/planner call; excludes physics, frame readback and logging',
        'peak_memory_mib_scope':'torch.cuda.max_memory_allocated / 2**20, reset before measured call',
    })

def record_after_dispatch(recorder, *, observation_time_s, output_available_time_s,
                          rgb_vchw_uint8, intrinsic_v33, optical_camera_to_world_v44,
                          executed_action, hidden, contact_values, estimated_node_positions_m,
                          object_start_m, candidate_object_paths_kh3,
                          candidate_scores, candidate_feasible, selected_sample_index,
                          prediction_dt_s, actual_budget, precision_probe=None,
                          tool_start_m=None, candidate_tool_paths_kh3=None,
                          weighted_object_path_h3=None, weighted_feasible=None,
                          candidate_actions_kha=None):
    """All arguments are actual recorded values, not guessed model attribute names.

    actual_budget = {'precision': actual profile, 'H': used H, 'K': used K,
                     'source': 'learned_allocator' or 'fixed_config',
                     'latency_ms': measured or None, 'peak_memory_mib': measured or None}
    Optional: utilities, configs, feasible, selected_config (see README).

    For a native model with predicted object positions [K,H,3], pass that tensor
    directly. If the Task 1 model only predicts latent states, decode with its
    own validated state head during recording; this exporter cannot invent XYZ.
    """
    rgb=np.asarray(plain(rgb_vchw_uint8))
    if rgb.ndim!=4 or rgb.shape[:2]!=(2,3):raise ValueError('Select one env: RGB [2,3,H,W]')
    frame_id=recorder.frame(observation_time_s, rgb.transpose(0,2,3,1), intrinsic_v33, optical_camera_to_world_v44)
    belief=contact_belief(hidden,contact_values,estimated_node_positions_m)
    rollout=candidate_rollout(object_paths_m=candidate_object_paths_kh3,object_start_m=object_start_m,
        scores=candidate_scores,feasible=candidate_feasible,selected_index=selected_sample_index,
        prediction_dt_s=prediction_dt_s,tool_paths_m=candidate_tool_paths_kh3,tool_start_m=tool_start_m,
        weighted_object_path_m=weighted_object_path_h3,weighted_feasible=weighted_feasible,
        candidate_actions=candidate_actions_kha)
    recorder.inference(frame_id=frame_id,t_s=float(observation_time_s),available_t_s=float(output_available_time_s),
        executed_action=executed_action,belief=belief,rollout=rollout,budget=actual_budget,probe=precision_probe)

# Integration outline (use the real evaluator's existing operations):
# recorder = make_recorder('/path/to/new_run', ACTUAL_CHECKPOINT, 'task1-episode-000')
# with recorder:
#     for control in ...:
#         observation = ...             # existing public observation
#         outputs = ...                 # existing main-model inference + planner
#         ...                           # existing action dispatch, unchanged
#         record_after_dispatch(...)    # map actual tensors to the explicit args above
#     recorder.frame(final_sim_time, final_rgb_vhwc, final_K, final_optical_c2w)
#
# Optional matched probes belong in a separate diagnostic pass outside policy
# timing, with frozen identical inputs and restored model precision afterwards.
# precision_probe = matched_precision_probe(
#     outputs={'FP32': actual_h32, 'FP16': actual_h16, 'W8A8': actual_h8},
#     matched_inputs={'hidden': frozen_hidden, 'node': frozen_node, 'actions': same_actions},
#     weights_sha256=recorder.meta['checkpoint_sha256'],
#     backends={'FP16': actual_backend16, 'W8A8': actual_backend8})
