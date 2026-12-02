"""Full-model prediction accuracy/cost tradeoff on fixed public TRAIN windows."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    binding=read(ROOT/'BINDINGS.json')
    for value in binding['inputs'].values():
        if sha(value['path'])!=value['sha256']:raise RuntimeError('Bound public prediction input changed')
    for name,digest in read(ROOT/'SOURCE_MANIFEST.json')['files'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Numerical sweep source changed')
    plan=read(binding['inputs']['plan']['path'])
    sys.path[:0]=[str(ROOT),plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path'],binding['normal_graph_source']]
    r=ROOT.parent
    sys.path.append(str(r/'operations/cohort-io-resume-v3'))
    import retry_cohort_io as io
    io.ALLOWED=(*io.ALLOWED,str(ROOT)+'/');io.install()
    import torch
    torch.set_num_threads(2)
    state=dict(phase='setup',pid=os.getpid(),formal=False,optimizer_updates=0,native_actions_executed=0,
        simulator_pose_or_contact_labels_used=False,full_architecture=True,standalone_latency_claim=False)
    def save(**values):
        state.update(values,epoch=time.time());p=ROOT/'status.pending'
        p.write_text(json.dumps(state,indent=2)+'\n');p.replace(ROOT/'status.json')
    save()
    try:
        from full_model import restore_full_model
        from joint_objective import observation_at,batch_windows
        from coupled_friction_completion_candidate import install as friction
        from normal_projection_history_candidate import install as history
        from consistent_residual_certificate_candidate import install as cone
        from joint_contact_velocity_candidate import install as jaw
        from normal_projection_graph_candidate import install as normal_graph
        from adaptive_predictor_substep_candidate import install as substep
        payload=torch.load(ROOT/'checkpoint.pt',map_location='cpu',weights_only=True)
        for name,digest in payload['contact_recovery_provenance']['source_files'].items():
            if sha(ROOT/name)!=digest:raise RuntimeError('Actual checkpoint physical helper changed')
        samples=[];reference_rows=[]
        for selected in binding['windows']:
            path=ROOT/'data'/selected['episode_id']
            raw=torch.load(path/'episode.pt',map_location='cpu',weights_only=True)
            fit=torch.load(path/'labels.pt',map_location='cpu',weights_only=True)
            reports=read(path/'report.json');n=len(raw['actions'])
            episode=dict(raw=raw,fit=fit,events={},qa=torch.ones(n,dtype=torch.bool))
            samples.append((episode,selected['start']))
            reference_rows.append([reports[selected['start']+4+k] for k in range(5)])
        episode=batch_windows(samples,3,5)
        results=[];baseline=None;belief=None
        for near in [.0005,.002,.005,.01]:
            model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],
                                     device='cuda:0',backend='cudagraph').eval()
            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')
            from pixel_likelihood_goal_plane_candidate import install as pixel_goal
            from support_consistent_rgb_geometry_v1 import install as support_RGB
            pixel_goal(model);support_RGB(model)
            for installer in [friction,history,cone,jaw]:installer(model)
            normal_graph(model)
            numerical=substep(model.physics,near)
            microsteps=[];original_step=model.physics.step
            def monitored_step(*args,**kwargs):
                result=original_step(*args,**kwargs)
                microsteps.append(int(model.physics._load_aware_microsteps))
                return result
            model.physics.step=monitored_step
            with torch.no_grad():
                if belief is None:
                    current=None
                    for frame in range(4):current=model.observe(observation_at(episode,frame,'cuda:0'),current)
                    if not bool(current.geometry_valid.all() and current.velocity_valid.all()):
                        raise RuntimeError('Fixed public causal history is not ready; no truth substitution')
                    belief=copy.deepcopy(current)
                actions=episode['raw']['actions'][3:8].transpose(0,1).to('cuda:0')
                save(phase='complete_H5_image_free_prediction',near_substep_s=near,
                     checkpoint_phase_updates=payload['resume']['phase_updates'],results=results)
                torch.cuda.synchronize();started=time.perf_counter()
                prediction=model.imagine(copy.deepcopy(belief),actions)
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                positions=prediction.object_position_m.detach().cpu()
                velocities=prediction.object_velocity_m_s.detach().cpu()
                probabilities=prediction.event_probability.detach().cpu()
                valid=prediction.step_validity.detach().cpu()
                errors=[];comparable=[]
                for row,refs in enumerate(reference_rows):
                    for k,ref in enumerate(refs):
                        if ref.get('accepted'):
                            error=float((positions[row,k]-torch.tensor(ref['position_m'])).norm()*1e6)
                            errors.append(error);comparable.append(dict(row=row,offset=k,error_um=error))
                result=dict(near_substep_s=near,all_fifteen_predicted_steps_valid=bool(valid.all()),
                    step_validity=valid.tolist(),forecast_wall_s_including_shape_checks=elapsed,microsteps_per_control=microsteps,
                    numerical_resolution=numerical,RGB_comparable_offsets=comparable,
                    mean_position_error_to_RGB_reference_um=sum(errors)/len(errors) if errors else None,
                    maximum_position_error_to_RGB_reference_um=max(errors) if errors else None)
                tensors=dict(positions=positions,velocities=velocities,event_probabilities=probabilities,valid=valid)
                torch.save(tensors,ROOT/('forecast-'+str(round(near*1e6))+'us.pt'))
                if baseline is None:
                    baseline=tensors;baseline['errors']={(v['row'],v['offset']):v['error_um'] for v in comparable}
                else:
                    delta=(positions-baseline['positions']).norm(dim=-1)*1e6
                    added=[v['error_um']-baseline['errors'][(v['row'],v['offset'])] for v in comparable]
                    result.update(mean_position_deviation_from_500us_um=float(delta.mean()),
                        maximum_position_deviation_from_500us_um=float(delta.max()),
                        mean_additional_RGB_error_um=sum(added)/len(added) if added else None,
                        maximum_additional_RGB_error_um=max(added) if added else None,
                        maximum_event_probability_deviation=float((probabilities-baseline['event_probabilities']).abs().max()))
                    result['prediction_resolution_criteria_passed']=bool(valid.all()) and bool(added) and (
                        result['mean_additional_RGB_error_um']<=1. and result['maximum_additional_RGB_error_um']<=3.
                        and result['maximum_event_probability_deviation']<=.05)
                results.append(result)
                save(phase='between_numerical_candidates',results=results)
                del model
                __import__("gc").collect();torch.cuda.empty_cache()
        save(phase='complete',results=results,preregistered_criteria=binding['accuracy_criteria'],
             full_B4_training_update_or_native_execution_admitted=False,
             scope='Adaptive numerical-resolution prediction experiment only; includes failed coarse attempts and full retries; no Task2 success or formal deployed latency claim')
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
