"""Continuously archive actual complete-task successes to A100; never invent samples."""
from pathlib import Path
import hashlib,json,posixpath,shlex,time,traceback
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute,copy

HERE=Path(__file__).resolve().parent
REMOTE='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-task-RGB-servo-cohort-v3'
FAST=REMOTE.rsplit('/',1)[0]+'/full-task-60substep-data-v1'
MATCHED=REMOTE.rsplit('/',1)[0]+'/full-task-60substep-cohort-v2'
RECOVERED=REMOTE.rsplit('/',1)[0]+'/full-task-60substep-cohort-v3-io-recovery'
DEST='/opt/qawm-contact/round11/full-task-RGB-servo-dataset-v3'
STATE=HERE/'COMPLETE_TASK_DATA_RELAY_STATUS.json'
# The600Hz pilot copies the first TRAIN reset. That replay stays development
# material even if the original collector catalogue called it TRAIN.
DEVELOPMENT_RESET_REPLAYS={'202611030001'}

def save(value):
    value=dict(value,epoch=time.time());tmp=STATE.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(STATE)

def atomic_remote(s,path,value):
    with s.open(path+'.pending','w') as f:f.write(json.dumps(value,indent=2))
    s.posix_rename(path+'.pending',path)

def main():
    deadline=time.time()+48*3600;video_done=(HERE/'complete-grasp-place-video-20261102/VIDEO_MANIFEST.json').exists()
    while time.time()<deadline:
        native=a100=ns=ts=None
        try:
            native=connection('219.223.181.7',25118);ns=native.open_sftp()
            live=read(ns,REMOTE+'/DATASET_PROGRESS.json');owner=read(ns,REMOTE+'/STATUS.json')
            try:owner=read(ns,MATCHED+'/STATUS.json')
            except OSError:pass
            try:owner=read(ns,RECOVERED+'/STATUS.json')
            except OSError:pass
            rows=list(live['episodes'])
            try:rows+=read(ns,FAST+'/DATASET_PROGRESS.json')['episodes']
            except OSError:pass
            try:rows+=read(ns,MATCHED+'/DATASET_PROGRESS.json')['episodes']
            except OSError:pass
            try:rows+=read(ns,RECOVERED+'/DATASET_PROGRESS.json')['episodes']
            except OSError:pass
            good=[r for r in rows if r.get('success') and r.get('endpoint',{}).get('success') and r.get('complete_grasp_place_stages_attempted')]
            index=dict(schema='qawm-genuine-full-task-public-data-index-v2',collection_root=REMOTE,
                provenance='RGB visual-servo train-data teacher, not learned QAWM success rate',
                public_observation_contract='Original dual RGB, robot state, optical calibration and known CAD/support only',
                actual_complete_successes=len(good),actual_successful_training_episodes=sum(r['split']=='train' and r['episode_id'] not in DEVELOPMENT_RESET_REPLAYS for r in good),
                actual_completed_attempts=len(rows),completed_failed_episodes_preserved_at_source=True,
                physical_rate_groups_must_be_selected_explicitly_not_silently_pooled=True,
                compression_only=True,teacher_trace_or_private_diagnostics_are_not_student_inputs=True,
                data_archiver_performs_no_optimizer_updates=True,episodes=[],epoch=time.time())
            if good:
                a100=connection('10.103.9.37',50791);ts=a100.open_sftp();mkdir(ts,DEST)
                for r in good:
                    rate=int(r['physics_hz'])
                    published_split='collector_development_replay' if r['episode_id'] in DEVELOPMENT_RESET_REPLAYS else r['split']
                    target=DEST+'/physics'+str(rate)+'Hz/'+published_split+'/'+r['episode_id']+'.pt.gz';receipt=target+'.receipt.json'
                    try:old=read(ts,receipt)
                    except OSError:old=None
                    if old is not None and old.get('raw_sha256')==r['shard_sha256']:
                        try:ts.stat(target)
                        except OSError:pass
                        else:
                            index['episodes'].append(old);continue
                    code=r'''from pathlib import Path
import gzip,hashlib,json,shutil
r=RECORD;p=Path(r['shard']);assert hashlib.sha256(p.read_bytes()).hexdigest()==r['shard_sha256']
out=p.with_suffix('.pt.gz')
if not out.exists():
 pending=out.with_suffix('.pending')
 with p.open('rb') as inp,gzip.open(pending,'wb',compresslevel=1) as target:shutil.copyfileobj(inp,target,length=1024*1024)
 pending.replace(out)
print(json.dumps(dict(path=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size)))
'''.replace('RECORD',repr(r))
                    compressed=json.loads(execute(native,'python3 -c '+shlex.quote(code),timeout=120))
                    if old is None or old.get('compressed_sha256')!=compressed['sha256']:
                        digest=copy(ns,ts,compressed['path'],target)
                        assert digest==compressed['sha256']
                        value=dict(episode_id=r['episode_id'],split=published_split,original_collection_split=r['split'],public_shard=target,
                            eligible_for_training=r['split']=='train' and r['episode_id'] not in DEVELOPMENT_RESET_REPLAYS,
                            development_reset_replay=r['episode_id'] in DEVELOPMENT_RESET_REPLAYS,
                            raw_sha256=r['shard_sha256'],compressed_sha256=digest,
                            actual_actions=r['actual_controls'],original_RGB_frames=r['RGB_frames'],
                            complete_grasp_place_success=True,actual_collection_source_sha256=r['collector_source_sha256'],
                            actual_collection_controller_settings=r['collector_controller_settings'],
                            collection_ended_epoch=r['ended_epoch'],
                            native_physics_hz=rate,control_hz=10,substeps_per_control=rate//10,
                            endpoint_metrics=r['endpoint'],private_endpoint_not_model_input=True)
                        atomic_remote(ts,receipt,value)
                    else:value=old
                    index['episodes'].append(value)
                index['structural_window_capacity_only']={str(H):sum(max(0,r['actual_actions']-H+1) for r in index['episodes'] if r['split']=='train') for H in [1,5,10]}
                index['structural_window_capacity_note']='Counts are contiguous lengths, not claims that visual/physics training gates have passed.'
                atomic_remote(ts,DEST+'/DATASET_INDEX.json',index)
                for rate in [600,4000]:
                    train=sorted((v for v in index['episodes'] if v.get('eligible_for_training') and v['native_physics_hz']==rate),key=lambda v:v.get('collection_ended_epoch',0))
                    if not train:continue
                    for size in [1,5,20,50,100,200]:
                        if len(train)<size:continue
                        snapshot_path=DEST+'/physics'+str(rate)+'Hz/FIRST_'+str(size)+'_SUCCESSFUL_TRAIN_EPISODES.json'
                        try:ts.stat(snapshot_path)
                        except OSError:
                            snapshot=dict(schema='qawm-shared-full-task-training-data-snapshot-v1',native_physics_hz=rate,
                                actual_successful_training_episodes=size,episodes=train[:size],
                                all_comparison_models_must_use_the_same_snapshot=True,
                                collected_task_successes_are_not_learned_model_SR=True,
                                purpose='Full-architecture fitting can use the fixed first20 snapshot while collection continues toward200',
                                actual_model_training_or_training_quality_qualification_claimed=False,epoch=time.time())
                            atomic_remote(ts,snapshot_path,snapshot)
                if not video_done:
                    from export_successful_full_task_video import export
                    video_done=bool(export())
            (HERE/'COMPLETE_TASK_DATA_INDEX.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
            save(dict(phase='relaying_actual_complete_task_data' if good else 'awaiting_first_genuine_full_task_success',
                actual_complete_successes=len(good),actual_completed_attempts=len(rows),destination=DEST,
                archived_successes=len(index['episodes']),first_actual_complete_video_exported=video_done,
                collection_owner_phase=owner['phase'],no_model_or_formal_SR_claim=True))
            if owner['phase'] in ['failed','collection_workers_terminal']:
                save(dict(phase='source_workers_terminal',actual_complete_successes=len(good),archived_successes=len(index['episodes']),owner=owner));return
        except Exception as error:
            save(dict(phase='retrying_data_archive',error=repr(error),traceback=traceback.format_exc(),fabricated_samples=0))
        finally:
            for obj in [ns,ts,native,a100]:
                if obj is not None:obj.close()
        time.sleep(45)
    save(dict(phase='bounded_archive_watch_finished',reason='48-hour archive limit reached'))

if __name__=='__main__':main()
