"""Deliver verified videos from the first actual success; no synthetic episodes."""
from pathlib import Path
import hashlib,json,time
from transfer_public_targets import connection
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
J=S+'/jobs/M0-transport-contactgate-v142-development-H10'
def state(**values):
    values.update(epoch=time.time());p=L/'VIDEO_DELIVERY_STATUS_V142.json';tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(values,indent=2),encoding='utf-8');tmp.replace(p)
def main():
    deadline=time.time()+7*86400
    while time.time()<deadline:
        c=None
        try:
            c=connection('219.223.181.7',25118);s=c.open_sftp();pending=[]
            for seed in [2026112101,2026112102]:
                root=J+'/seed'+str(seed)
                try:
                    with s.open(root+'/status.json') as f:trial=json.load(f)
                except IOError:pending.append(dict(seed=seed,phase='not_started'));continue
                if trial.get('success') is not True:
                    pending.append(dict(seed=seed,phase=trial.get('phase'),controls=trial.get('executed_controls')));continue
                try:
                    with s.open(root+'/visualization-v129/VIDEO_READY.json') as f:ready=json.load(f)
                except IOError:pending.append(dict(seed=seed,phase='actual_success_waiting_video_encode'));continue
                assert ready['actual_success'] is True and ready['generated_future_RGB'] is False
                assert ready['sensor_view_order']==['fixed_detail','wrist']
                assert ready['renderer_version']==129
                out=L/'task2-success-model-videos-v142'/('seed'+str(seed));out.mkdir(parents=True,exist_ok=True)
                deliveries=[]
                for name in ['dualRGB_GRU_contact_graph.mp4','candidate_trajectories_world_model.mp4','VIDEO_READY.json']:
                    remote=root+'/visualization-v129/'+name;destination=out/name;temporary=destination.with_suffix(destination.suffix+'.pending')
                    s.get(remote,str(temporary));assert temporary.stat().st_size==s.stat(remote).st_size
                    digest=hashlib.sha256(temporary.read_bytes()).hexdigest();temporary.replace(destination)
                    deliveries.append(dict(path=str(destination),bytes=destination.stat().st_size,sha256=digest))
                (out/'ACTUAL_SUCCESS_STATUS.json').write_text(json.dumps(trial,indent=2),encoding='utf-8')
                state(phase='actual_success_videos_delivered',episode_seed=seed,remote_episode=root,files=deliveries,formal_SR=None)
                return
            state(phase='waiting_actual_success_and_verified_videos',pending=pending,formal_SR=None)
        except Exception as e:state(phase='retrying_connection_or_delivery',error=repr(e))
        finally:
            if c is not None:c.close()
        time.sleep(30)
    state(phase='bounded_delivery_wait_expired_no_success_fabricated',formal_SR=None)
if __name__=='__main__':main()
