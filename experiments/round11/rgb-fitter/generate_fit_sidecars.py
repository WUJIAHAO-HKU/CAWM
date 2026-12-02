"""Freeze image-derived labels separately from a current-frame sensor cache.

No simulator diagnostic is read. Dataset shards must satisfy the existing public
whitelist. Each fit is independent; neither earlier nor later frames initialize it.
"""
# Execution environment is exclusively the launcher's responsibility.
import argparse,concurrent.futures,hashlib,json,multiprocessing,sys
from pathlib import Path
import numpy as np
import torch
import visual_pose_fit_mesh_v1 as fit
from robot_geometry import DeclaredNeedleCAD

FIELDS=('rgb','intrinsic','camera_to_world','finger_tip_m','joint_position_rad',
        'finger_joint_position_m','hand_yaw_rad','support_plane_z_m','support_center_xy_m','support_half_width_m')
ROOT=Path(__file__).parent
FIT_SHA=hashlib.sha256((ROOT/'visual_pose_fit_mesh_v1.py').read_bytes()).hexdigest()

CLIP_SHA=hashlib.sha256((ROOT/'cad_frustum_clip.py').read_bytes()).hexdigest()
CAD_SHA=hashlib.sha256((ROOT/'declared-robot-colliders.json').read_bytes()).hexdigest()
FK_SHA=hashlib.sha256((ROOT/'robot_geometry.py').read_bytes()).hexdigest()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def input_sha(observation,known_edge_m):
    h=hashlib.sha256()
    h.update(json.dumps(dict(fitter=FIT_SHA,cad=CAD_SHA,kinematics=FK_SHA,
                            known_edge_m=float(known_edge_m),cad_frustum_clip_sha256=CLIP_SHA),sort_keys=True).encode())
    for key in FIELDS:
        a=observation[key]
        if isinstance(a,torch.Tensor):a=a.detach().cpu().numpy()
        a=np.ascontiguousarray(a)
        h.update(key.encode());h.update(str(a.dtype).encode())
        h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()

def work(job):
    frame,obs,edge=job
    cad=DeclaredNeedleCAD(ROOT/'declared-robot-colliders.json')
    r=fit.fit_cube_pose(dict(zip(fit.VIEW_ORDER,obs['rgb'].transpose(0,2,3,1))),
        obs['intrinsic'],obs['camera_to_world'],edge,
        finger_tip_m=obs['finger_tip_m'],joint_position_rad=obs['joint_position_rad'],
        finger_joint_position_m=obs['finger_joint_position_m'],
        hand_yaw_rad=float(obs['hand_yaw_rad'].item()),cad=cad,
        support_plane_z_m=obs['support_plane_z_m'],support_center_xy_m=obs['support_center_xy_m'],support_half_width_m=obs['support_half_width_m'])
    return json.loads(json.dumps(dict(frame=frame,input_sha256=input_sha(obs,edge),**r),default=fit._json_value))

def write_episode(entry,source,output,edge,reports):
    raw=torch.load(source,map_location='cpu',weights_only=True)
    if set(raw)-{'observations','actions','rewards','labels'}:
        raise ValueError('only public training shards accepted')
    obs=raw['observations'];n=len(obs['rgb'])
    if len(reports)!=n or [r['frame'] for r in reports]!=list(range(n)):
        raise ValueError('report frames must exactly match the public shard')
    labels=dict(com_projection_px=torch.zeros(n,2,2),com_projection_visible=torch.zeros(n,2,dtype=torch.bool),
        object_corners_px=torch.zeros(n,2,8,2),object_corners_visible=torch.zeros(n,2,8,dtype=torch.bool),
        fit_valid=torch.zeros(n,dtype=torch.bool))
    cache=[]
    for t,r in enumerate(reports):
        digest=input_sha({k:obs[k][t] for k in FIELDS},edge)
        if r.get('input_sha256',digest)!=digest:raise ValueError('report current-input hash mismatch')
        r['input_sha256']=digest
        record=dict(input_sha256=digest,accepted=bool(r['accepted']),frame_index=t,
                    reason=r['reason'],quaternion_wxyz=None)
        if r['accepted']:
            p=np.asarray(r['position_m']);k=obs['intrinsic'][t].double().numpy()
            c=obs['camera_to_world'][t].double().numpy()
            optical=np.einsum('vji,vj->vi',c[:,:3,:3],p[None]-c[:,:3,3])
            pixel=np.einsum('vij,vj->vi',k,optical);pixel=pixel[:,:2]/pixel[:,2:]
            labels['com_projection_px'][t]=torch.tensor(pixel,dtype=torch.float32)
            labels['com_projection_visible'][t]=True
            labels['object_corners_px'][t]=torch.tensor(r['object_corners_px'],dtype=torch.float32)
            labels['object_corners_visible'][t]=torch.tensor(r['object_corners_visible'],dtype=torch.bool)
            labels['fit_valid'][t]=True
            record.update(quaternion_wxyz=r['quaternion_wxyz'],com_projection_px=pixel.tolist(),
                          boundary_rms_px=r['metrics']['boundary_rms_px'])
        cache.append(record)
    stem=f"episode-{entry['episode_id']}"
    labelpath=output/(stem+'-labels.pt');torch.save(labels,labelpath)
    cachepath=output/(stem+'-sensor.json');cachepath.write_text(json.dumps(cache,indent=2))
    reportpath=output/(stem+'-fit-report.json');reportpath.write_text(json.dumps(reports,indent=2))
    return dict(episode_id=str(entry['episode_id']),split=entry['split'],shard=labelpath.name,sha256=sha(labelpath),
                source_shard_sha256=sha(source),measurement_cache=cachepath.name,measurement_cache_sha256=sha(cachepath),
                report=reportpath.name,report_sha256=sha(reportpath),accepted=int(labels['fit_valid'].sum()),frames=n)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episode',action='append',required=True)
    parser.add_argument('--known-edge-m',type=float,default=50e-6)
    parser.add_argument('--existing-report',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    m=json.loads(args.dataset_manifest.read_text());args.output.mkdir(parents=True,exist_ok=False)
    entries=[e for e in m['episodes'] if str(e['episode_id']) in args.episode]
    if len(entries)!=len(args.episode):raise ValueError('requested episodes missing or duplicated')
    if args.existing_report and len(entries)!=1:raise ValueError('report reuse must name exactly one episode')
    records=[]
    for entry in entries:
        source=args.dataset_manifest.parent/entry['shard']
        expected=entry.get('sha256')
        if expected and expected!=sha(source):raise ValueError('source shard checksum mismatch')
        if args.existing_report:
            report=json.loads(args.existing_report.read_text())
            if str(report['episode_id'])!=str(entry['episode_id']):raise ValueError('report episode mismatch')
            if report.get('fitter_sha256')!=FIT_SHA or report.get('source_shard_sha256')!=sha(source):
                raise ValueError('report reuse requires frozen fitter and immutable source checksums')
            # This path is for the already-run frozen algorithm audit only. Its
            # immutable source/calibration and algorithm provenance are recorded.
            reports=report['results']
        else:
            raw=torch.load(source,map_location='cpu',weights_only=True)
            if set(raw)-{'observations','actions','rewards','labels'}:raise ValueError('forbidden shard fields')
            obs=raw['observations']
            jobs=[(i,{k:obs[k][i].numpy() for k in FIELDS},args.known_edge_m) for i in range(len(obs['rgb']))]
            with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
                reports=list(pool.map(work,jobs))
        records.append(write_episode(entry,source,args.output,args.known_edge_m,reports))
    manifest=dict(schema='qawm-rgb-cuboid-fit-v1',source_dataset_manifest_sha256=sha(args.dataset_manifest),
        fitter_sha256=FIT_SHA,cad_frustum_clip_sha256=CLIP_SHA,robot_cad_sha256=CAD_SHA,robot_kinematics_sha256=FK_SHA,
        known_edge_m=args.known_edge_m,ground_truth_used=False,future_frames_used=False,
        position_semantics='rgb_fitted_physical_center',
        measurement_semantics='current-frame algorithmic RGB/CAD sensor; COM reconstructed from projected centre; q is estimate, not supervision',
        online_full_loop_latency_validated=False,orientation_qualified=False,episodes=records)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest))

if __name__=='__main__':main()
