"""Independent held-out H1/5/10; image-free rollouts, no optimizer or actions."""
import argparse,json,os,time
from pathlib import Path
from evaluation_contract import atomic_json,verify_file


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=float,default=6900);a=p.parse_args();plan=json.loads(a.plan.read_text());out=a.output
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    if os.environ.get('QAWM_EVALUATION_LEASE_OWNER')!='1':raise RuntimeError('Exclusive evaluation lease required')
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch
    from policy_package import FloatPolicyPackage
    from qualification_worker import load_public_reference
    from run_independent_evaluation import distribution
    package=FloatPolicyPackage(plan,device='cuda:0',qualification_only=True)
    data=load_public_reference(plan,'prediction_ready')
    contract=json.loads(verify_file(plan['training_protocol']).read_text())
    expected=list(map(str,contract['data']['prediction_test_reserved']))
    if [str(e['entry']['episode_id']) for e in data.episodes]!=expected:raise ValueError('All8 independent prediction IDs required')
    from full_model import _triangulate,project_points
    from Mini.contact_physics_v1.native_model.contracts import PublicObservation
    rawpath=out/'window-results.jsonl'
    records=[json.loads(line) for line in rawpath.read_text().splitlines()] if rawpath.is_file() else []
    done={(r['episode_id'],r['start'],r['H']) for r in records}
    def observe(e,t):return PublicObservation(**{k:v[t:t+1].to('cuda:0') for k,v in e['raw']['observations'].items()})
    complete=True
    with rawpath.open('a') as log:
        for e in data.episodes:
            eid=str(e['entry']['episode_id']);T=len(e['raw']['observations']['rgb'])
            for H in (1,5,10):
                for start in range(max(0,T-3-H)):
                    if (eid,start,H) in done:continue
                    if time.monotonic()-started>=a.max_seconds:complete=False;break
                    anchor=start+3;row=dict(episode_id=eid,start=start,H=H,full_chain_valid=False,offsets=[])
                    try:
                        with torch.no_grad():
                            belief=None
                            for t in range(start,anchor+1):belief=package.model.observe(observe(e,t),belief,initial_velocity_is_known_zero=False)
                            if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):
                                row['reason']='current_learned_geometry_or_causal_velocity_rejected'
                            else:
                                prediction=package.model.imagine(belief,e['raw']['actions'][anchor:anchor+H][None].to('cuda:0'))
                                flags=prediction.step_validity[0]&e['qa'][anchor:anchor+H].to('cuda:0')
                                row['per_offset_physics_and_QA']=flags.cpu().tolist();row['full_chain_valid']=bool(flags.all())
                                for k in range(H):
                                    t=anchor+k+1;o=observe(e,t)
                                    pixels=e['fit']['com_projection_px'][t:t+1].to('cuda:0')
                                    visible=e['fit']['com_projection_visible'][t:t+1].to('cuda:0').bool()&e['fit']['fit_valid'][t].to('cuda:0').bool()
                                    ref,_,geo=_triangulate(pixels[:,:,None,:],o.intrinsic,o.camera_to_world,return_diagnostics=True)
                                    refvalid=bool(visible.all() and geo['valid'].all())
                                    projected,depth=project_points(prediction.object_position_m[:,k:k+1],o.intrinsic,o.camera_to_world)
                                    offset=dict(k=k+1,weak_reference_valid=refvalid,
                                        visible_COM_views=visible.cpu().tolist(),error3D_m=None,per_view_COM_error_px=None)
                                    if row['full_chain_valid'] and refvalid:
                                        offset['error3D_m']=float((prediction.object_position_m[0,k]-ref[0,0]).norm())
                                        offset['per_view_COM_error_px']=(projected[:,:,0]-pixels).norm(dim=-1).cpu().tolist()
                                    target=e['events']['event_target'][anchor+k].to('cuda:0')
                                    mask=e['events']['event_mask'][anchor+k].to('cuda:0').bool()
                                    prob=prediction.event_probability[0,k]
                                    known=mask&row['full_chain_valid']
                                    offset['event_positive']=((target>=.5)&known).cpu().tolist()
                                    offset['event_negative']=((target<.5)&known).cpu().tolist()
                                    offset['event_unknown']=(~mask).cpu().tolist()
                                    offset['event_TP']=((prob>=.5)&(target>=.5)&known).cpu().tolist()
                                    offset['event_FP']=((prob>=.5)&(target<.5)&known).cpu().tolist()
                                    offset['event_FN']=((prob<.5)&(target>=.5)&known).cpu().tolist()
                                    offset['event_Brier_masked']=((prob-target).square()*known).cpu().tolist()
                                    row['offsets'].append(offset)
                    except Exception as error:row['reason']=repr(error)
                    log.write(json.dumps(row)+'\n');log.flush();records.append(row)
                if not complete:break
            if not complete:break
    summary={}
    for H in (1,5,10):
        rows=[r for r in records if r['H']==H]
        assigned=sum(max(0,len(e['raw']['observations']['rgb'])-3-H) for e in data.episodes)
        values=[k['error3D_m'] for r in rows for k in r['offsets'] if k['error3D_m'] is not None]
        terminal=[r['offsets'][-1]['error3D_m'] for r in rows if len(r['offsets'])==H and r['offsets'][-1]['error3D_m'] is not None]
        summary[str(H)]=dict(assigned_windows=assigned,computed_windows=len(rows),full_chain_valid_windows=sum(r['full_chain_valid'] for r in rows),
            all_visible_offsets_COM3D=distribution(values),terminal_COM3D=distribution(terminal),missing_or_rejected_windows=assigned-sum(r['full_chain_valid'] for r in rows))
    atomic_json(out/'prediction-summary.json',dict(complete=complete,checkpoint_sha256=plan['checkpoint']['sha256'],
        camera_condition_sha256=plan['sensor_contract']['sha256'],source_prediction_ready=plan['prediction_ready'],
        all8_registered_IDs=expected,per_H=summary,optimizer_updates=0,task_actions_executed=0,
        future_images_or_labels_in_imagination=False,full_H_invalid_prefixes_not_scored=True))
    atomic_json(out/'status.json',dict(phase='complete' if complete else 'bounded_incomplete',complete=complete,optimizer_updates=0))


if __name__=='__main__':main()
