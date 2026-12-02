"""Training-only localization census; no native actions or optimizer updates."""
from pathlib import Path
import os,sys,json,time,argparse,shutil,hashlib,traceback
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch

p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--role',default='M0');p.add_argument('--tag',required=True)
a=p.parse_args();r=Path(a.root);out=r/'diagnostics'/('visual-'+a.role+'-'+a.tag);out.mkdir(parents=True,exist_ok=False)
started=time.time();status={'phase':'setup','pid':os.getpid(),'training_only':True,'optimizer_updates':0}
def save(**extra):
 status.update(extra,epoch=time.time());temp=out/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(out/'status.json')
try:
 torch.set_num_threads(2)
 source=r/'source';runtime=Path('/opt/qawm-contact/round11/integrated-release-v7-margin2')
 sys.path[:0]=[str(source),str(runtime),'/opt/qawm-contact/source-v4-kernel5']
 from full_model import restore_full_model
 from joint_data import PublicJointEpisodes
 from joint_objective import observation_at,batch_windows
 cp=r/f'runs/{a.role}/seed0/grounding/checkpoint.pt';shutil.copyfile(cp,out/'checkpoint.pt')
 payload=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
 variant=None
 if a.role!='M0':
  import importlib.util
  path=Path(payload['training_protocol']['variant_source'])
  if hashlib.sha256(path.read_bytes()).hexdigest()!=payload['training_protocol']['variant_helper_sha256']:raise ValueError('Variant source changed')
  spec=importlib.util.spec_from_file_location('qawm_variant',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);variant=module.build_variant
 model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=payload['training_protocol']['runtime_manifest_sha256'],variant_builder=variant).eval()
 ready=json.loads((r/'READY.json').read_text());b=ready['bindings']
 data=PublicJointEpisodes(b['dataset']['path'],b['dataset']['sha256'],b['labels']['path'],b['labels']['sha256'],
  b['quality']['path'],b['quality']['sha256'],events=b['events']['path'],event_sha=b['events']['sha256'],
  reward_sidecar=b['rewards']['path'],reward_sha=b['rewards']['sha256'])
 samples=[(e,f) for e in data.episodes for f in range(len(e['raw']['observations']['rgb']))]
 pixels=[];target=[];masks=[];valid=[];fresh=[];visibility=[];reports=[]
 save(phase='current_frame_batched_inference',parent_phase_updates=payload['resume']['phase_updates'])
 with torch.inference_mode():
  for offset in range(0,len(samples),16):
   chosen=samples[offset:offset+16];episode=batch_windows(chosen,0,0);o=observation_at(episode,0,'cpu');belief=model.observe(o)
   pred=belief.keypoint_pixels.cpu();ref=torch.stack((episode['fit']['com_projection_px'][0],episode['fit']['marker_projection_px'][0]),2)
   mask=torch.stack((episode['fit']['com_projection_visible'][0].bool()&episode['fit']['fit_valid'][0,:,None].bool(),episode['fit']['marker_reference_valid'][0].bool()),2)
   pixels.append(pred);target.append(ref);masks.append(mask);valid.append(belief.geometry_valid.cpu());fresh.append(belief.fresh_geometry_valid.cpu());visibility.append(belief.visibility_logits.sigmoid().cpu())
 pixels=torch.cat(pixels);target=torch.cat(target);masks=torch.cat(masks);valid=torch.cat(valid);fresh=torch.cat(fresh);visibility=torch.cat(visibility)
 error=(pixels-target).norm(dim=-1);summary=[]
 for key,name in enumerate(['object_COM','square_marker_centre']):
  views=[]
  for view,label in enumerate(['fixed_global','wrist_detail']):
   mask=masks[:,view,key];values=error[:,view,key][mask]
   views.append(dict(view=label,reference_count=int(mask.sum()),median_pixel_error=float(values.median()),p95_pixel_error=float(torch.quantile(values,.95)),
    max_pixel_error=float(values.max()),under3px=int((values<=3).sum()),
    known_reference_predicted_visible=int((visibility[:,view,key][mask]>=.5).sum())))
  summary.append(dict(keypoint=name,views=views,geometry_valid_frames=int(valid[:,key].sum())))
 indices=0;eligible_pairs=0;byepisode=[]
 for e in data.episodes:
  n=len(e['raw']['observations']['rgb']);v=valid[indices:indices+n];f=fresh[indices:indices+n]
  # A diagnostic lower bound based on fresh successive RGB measurements.
  # Full GRU/world-prior/physics readiness is assessed by the actual trainer.
  count=int((f[:-1,0]&v[:-1,0]&f[1:,0]&v[1:].all(-1)).sum());eligible_pairs+=count
  byepisode.append(dict(episode_id=e['entry']['episode_id'],current_geometry_valid_frames=int(v.all(-1).sum()),fresh_consecutive_pair_lower_bound=count));indices+=n
 torch.save(dict(predicted_pixels=pixels,reference_pixels=target,reference_masks=masks,geometry_valid=valid,visibility=visibility),out/'public_training_predictions.pt')
 save(phase='complete',summary=summary,episodes=byepisode,current_both_geometry_valid_frames=int(valid.all(-1).sum()),
  fresh_consecutive_pair_lower_bound=eligible_pairs,elapsed_s=time.time()-started,
  scope='TRAIN current-frame RGB reference census only; not full posterior-history/physics qualification and not test accuracy')
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
