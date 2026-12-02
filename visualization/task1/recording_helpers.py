"""Explicit tensor-to-log adapters. No torch dependency, model calls or policy changes."""
import hashlib
import numpy as np
from task1_visualize import plain, array, require

def contact_belief(hidden, contact_values, node_positions_m=None,
                   node_names=('Shaft','Left jaw','Right jaw','Receiver'), value_kind='score'):
    """One environment only. Remove the batch dimension at the call site.

    contact_values[i] describes the actual model edge (node 0, node i+1).
    Supply different node_names/edge maps when Task 1 uses other interfaces;
    do not rename an unrelated feature as a contact score.
    """
    h=array(plain(hidden),name='hidden');require(h.ndim==1,'Select one environment hidden vector')
    p=array(plain(contact_values),(len(node_names)-1,),'contact values')
    b={'hidden':h.tolist(),'node_names':list(node_names),'value_kind':value_kind,
       'edges':[{'source':0,'target':i+1,'value':float(v)} for i,v in enumerate(p)]}
    if node_positions_m is not None:b['node_positions_m']=array(plain(node_positions_m),(len(node_names),3),'node positions').tolist()
    return b

def candidate_rollout(*, object_paths_m, object_start_m, scores, feasible, selected_index,
                      prediction_dt_s, score_direction='max', tool_paths_m=None,
                      tool_start_m=None, weighted_object_path_m=None, weighted_feasible=None,
                      candidate_actions=None):
    """Use the actual final planner iteration. Shapes [K,H,3], [K], [K].

    Positions are world meters, future steps only (not the initial pose).
    Invalid candidate scores may be +/-inf in a planner; serialize them as null.
    A feasible candidate with nonfinite score is an error, never silently fixed.
    selected_index is the logged sample index, NOT a recomputed argmax.
    Weighted MPPI actions may be executed instead of that sample. Log the
    actually sent first action with recorder.inference(executed_action=...).
    """
    p=array(plain(object_paths_m),name='object paths');require(p.ndim==3 and p.shape[-1]==3,'Expected [K,H,3]')
    s=np.asarray(plain(scores),dtype=float).reshape(-1);v=np.asarray(plain(feasible),dtype=bool).reshape(-1)
    require(s.shape==v.shape==(len(p),),'Score/feasible length mismatch')
    require(np.isfinite(s[v]).all(),'Nonfinite score for a feasible candidate')
    r={'object_paths_m':p.tolist(),'object_start_m':plain(object_start_m),
       'scores':[float(x) if np.isfinite(x) else None for x in s],
       'feasible':v.tolist(),'selected_index':int(selected_index),'prediction_dt_s':float(prediction_dt_s),'score_direction':score_direction}
    for key,value in [('tool_paths_m',tool_paths_m),('tool_start_m',tool_start_m),
                      ('weighted_object_path_m',weighted_object_path_m),('weighted_feasible',weighted_feasible),('candidate_actions',candidate_actions)]:
        if value is not None:r[key]=plain(value)
    return r

def matched_precision_probe(*, outputs, matched_inputs, weights_sha256, backends):
    """Package ALREADY COMPUTED hidden outputs [A,C] for three profiles.

    Caller must actually reuse the same belief/geometry/actions and checkpoint.
    matched_inputs is a dict of those exact input arrays (not filenames).
    This function hashes inputs and serializes outputs; it never executes QAT,
    quantizes tensors, casts FP32 outputs to imitate FP16, or benchmarks CUDA.
    backends must say e.g. 'CUDA FP16', 'CUDA INT8 GEMM', or 'fake quantization'
    according to the actual operator used.
    """
    require(set(outputs)=={'FP32','FP16','W8A8'},'Supply exactly three actual precision outputs')
    require(bool(matched_inputs),'Matched input arrays are required')
    h=hashlib.sha256()
    for key,value in sorted(matched_inputs.items()):
        a=np.ascontiguousarray(plain(value))
        require(a.dtype.kind in 'biuf' and np.isfinite(a).all(),'Probe inputs must be finite numeric arrays')
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return {'hidden':plain(outputs),'input_sha256':h.hexdigest(),'weights_sha256':weights_sha256,'backends':dict(backends)}
