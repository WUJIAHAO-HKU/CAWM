"""Replay actual model-generated contact-QP inputs from one fixed TRAIN action.

The entire learned model executes once on permitted RGB/robot history. Only
its own numerical projection inputs are recorded, then compared on CPU.
There is no simulator, training update, executed robot action or formal timing.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
RUNTIME=B/'round11/integrated-release-v7-margin2'
BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
sys.path[:0]=[str(ROOT),str(T/'source'),str(RUNTIME),str(B/'source-v4-kernel5'),str(BACKEND)]
import torch
torch.set_num_threads(2)
import normal_feasibility
from certified_warm_basis_candidate import CertifiedWarmProjection
from normal_projection_history_candidate import history_projection

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def cloned(value):
    if torch.is_tensor(value):return value.detach().clone()
    if isinstance(value,dict):return {k:cloned(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(cloned(v) for v in value)
    return value


def main():
    status=dict(phase='loading_fixed_completed_H5_and_TRAIN_window',GPU_jobs_started=0,
        optimizer_updates=0,real_robot_actions_executed=0,simulator_truth_inputs=False)
    def save(**v):
        status.update(v);(ROOT/'REAL_WINDOW_STATUS.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        checkpoint=T/'exports/M0-H5-complete-development-v1/checkpoint.pt'
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert payload['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
        from full_model import restore_full_model
        from joint_objective import observation_at,batch_windows
        from coupled_friction_completion_candidate import install as friction
        from normal_projection_history_candidate import install as history
        from consistent_residual_certificate_candidate import install as cone
        from joint_contact_velocity_candidate import install as jaw
        from normal_projection_graph_candidate import install as normal_graph,GraphNormalProjection
        model=restore_full_model(payload,runtime_path=str(RUNTIME),runtime_sha256=sha(RUNTIME/'source-manifest.json'),
            device='cpu',backend='tensor').eval()
        assert sum(p.numel() for p in model.parameters())==1098888
        for fn in [friction,history,cone,jaw]:fn(model)
        normal_graph(model)
        dataset=T/'phase-H10/data/dataset/manifest.json';labels=T/'phase-H10/data/labels/manifest.json'
        entry=next(row for row in read(dataset)['episodes'] if row['episode_id']=='2026111401')
        fit_entry=next(row for row in read(labels)['episodes'] if row['episode_id']==entry['episode_id'])
        assert entry['split']=='train' and fit_entry['split']=='train'
        raw_path=dataset.parent/entry['shard'];fit_path=labels.parent/fit_entry['shard']
        assert sha(raw_path)==entry['sha256'] and sha(fit_path)==fit_entry['sha256']
        raw=torch.load(raw_path,map_location='cpu',weights_only=True)
        fit=torch.load(fit_path,map_location='cpu',weights_only=True)
        item=dict(raw=raw,fit=fit,events={},qa=torch.ones(len(raw['actions']),dtype=torch.bool))
        episode=batch_windows([(item,0)],3,1)
        packets=[];original_call=GraphNormalProjection.__call__;total_calls=[0]
        def traced(handle,velocity,omega,**kwargs):
            result=original_call(handle,velocity,omega,**kwargs)
            total_calls[0]+=1
            if len(packets)<256:
                packets.append(dict(velocity=cloned(velocity),omega=cloned(omega),kwargs=cloned(kwargs),
                    with_history=handle.with_history,expected=cloned(result)))
            return result
        with torch.no_grad():
            belief=None
            for frame in range(4):belief=model.observe(observation_at(episode,frame,'cpu'),belief)
            assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
            GraphNormalProjection.__call__=traced
            save(phase='recording_actual_full_model_H1_contact_QPs',checkpoint_sha256=sha(checkpoint),logical_parameters=1098888)
            started=time.perf_counter()
            try:prediction=model.imagine(belief,episode['raw']['actions'][3:4].transpose(0,1))
            finally:GraphNormalProjection.__call__=original_call
            model_forecast_wall=time.perf_counter()-started
            physics_valid=prediction.step_validity.tolist()
            torch.save(packets,ROOT/'MODEL_NUMERICAL_INPUTS.pt')
            assert packets,'Projection tracing did not execute'
            references={False:normal_feasibility.normal_project,True:history_projection()}
            candidates={key:CertifiedWarmProjection(fn,with_history=key) for key,fn in references.items()}
            maximum_error=0.;same_branch=True;bitwise=True;comparisons=[]
            save(phase='comparing_actual_numerical_projection_trace',projection_inputs=len(packets))
            for i,packet in enumerate(packets):
                kw=packet['kwargs'].copy()
                if not packet['with_history']:kw.pop('upstream_bound',None)
                expected=packet['expected'];candidate=candidates[packet['with_history']]
                actual=candidate(packet['velocity'],packet['omega'],**kw)
                assert torch.equal(expected[3],actual[3]),i
                same_branch &=torch.equal(expected[4]['selected_basis_candidate'],actual[4]['selected_basis_candidate'])
                assert same_branch,(i,expected[4]['selected_basis_candidate'],actual[4]['selected_basis_candidate'])
                for output in [0,1,2]:
                    factor=kw['side'] if output==1 else 1.
                    maximum_error=max(maximum_error,float((expected[output]-actual[output]).abs().max()*factor))
                    bitwise &=torch.equal(expected[output],actual[output])
                    assert torch.allclose(expected[output]*factor,actual[output]*factor,rtol=2e-5,atol=2e-9),(i,maximum_error)
                comparisons.append(dict(index=i,with_history=packet['with_history'],batch=len(packet['velocity']),
                    source_projection_valid=expected[3].tolist(),restricted_or_full_bases_evaluated=actual[4]['candidate_count']))
            timings={}
            for name in ['original_reference','certified_warm']:
                if name=='certified_warm':candidates={key:CertifiedWarmProjection(fn,with_history=key) for key,fn in references.items()}
                started=time.perf_counter()
                for packet in packets:
                    kw=packet['kwargs'].copy()
                    if not packet['with_history']:kw.pop('upstream_bound',None)
                    fn=references[packet['with_history']] if name=='original_reference' else candidates[packet['with_history']]
                    fn(packet['velocity'],packet['omega'],**kw)
                timings[name]=time.perf_counter()-started
        result=dict(phase='passed_actual_model_generated_normal_QP_replay',
            full_model_parameters=1098888,actual_parent_training=payload['resume']['phase_updates'],
            checkpoint_sha256=sha(checkpoint),dataset_sha256=sha(dataset),labels_sha256=sha(labels),
            fixed_TRAIN_window=dict(episode_id=entry['episode_id'],start=0,burn_in=3,horizon=1),
            actual_model_forecast_physical_validity=physics_valid,total_projection_calls=total_calls[0],
            retained_projection_inputs=len(packets),all_selected_global_bases_equal=same_branch,
            all_forward_outputs_bitwise_equal=bitwise,maximum_scaled_forward_error_m_s=maximum_error,
            CPU_projection_trace_replay_seconds=timings,CPU_full_model_forecast_seconds=model_forecast_wall,
            warm_statistics={str(key):value.stats for key,value in candidates.items()},comparisons=comparisons,
            numerical_inputs_sha256=sha(ROOT/'MODEL_NUMERICAL_INPUTS.pt'),
            source_sha256=sha(ROOT/'certified_warm_basis_candidate.py'),
            GPU_jobs_started=0,optimizer_updates=0,real_robot_actions_executed=0,
            native_or_training_admitted=False,
            scope='CPU model-generated projection trace only; not native MPC latency, task accuracy or a formal update')
        (ROOT/'REAL_WINDOW_PROOF.json').write_text(json.dumps(result,indent=2));save(phase='complete',proof='REAL_WINDOW_PROOF.json')
        print(json.dumps({k:v for k,v in result.items() if k not in ['comparisons','warm_statistics']}))
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
