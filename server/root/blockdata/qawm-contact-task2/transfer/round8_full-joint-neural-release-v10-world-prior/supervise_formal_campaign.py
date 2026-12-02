"""Owned two-GPU formal queue; bounded resumable blocks, never fake completion.

Config supplies immutable source/data bindings. Joint event/reward bindings may
arrive separately after visual grounding; once a joint phase begins their hashes
are pinned by the child checkpoint. All actual training remains in the child,
which owns the physical GPU lease. The supervisor never kills another owner.
"""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
def counts_from_checkpoint(path):
    # CPU-only metadata inspection; no model is instantiated by supervisor.
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    return payload['resume']['phase_updates'],payload['training_protocol']


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)
    owner=(a.output/'supervisor.lock').open('a+');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # This is an executable's environment, never an imported observation library.
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    root=Path(cfg['training_source']).resolve();manifest=root/'source-manifest.json'
    if sha(manifest)!=cfg['training_source_manifest_sha256']:raise ValueError('Training release changed')
    sm=json.loads(manifest.read_text())
    for name,digest in sm['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or sha(path)!=digest:raise ValueError('Training helper changed:'+name)
    campaign=Path(cfg['campaign']);protocol=json.loads((campaign/'training_protocol.json').read_text())
    targets={'grounding':protocol['observation_grounding']['optimizer_updates']}
    targets.update({f"H{row['H']}":row['motion_bearing_optimizer_updates'] for row in protocol['float_joint']['schedule']})
    immutable={n:sha(campaign/n) for n in protocol['immutable_campaign_files']}
    if cfg['block_hard_seconds']>7200 or cfg['block_internal_seconds']>=cfg['block_hard_seconds']:raise ValueError('Owned blocks must remain bounded by7200s')
    expected_queue=[dict(variant=v,seed=s) for v in ('M0','A1','A2','A3') for s in protocol['seeds']]
    if cfg['queue']!=expected_queue:raise ValueError('Preregistered main-three-seed then matched-ablation FIFO changed')
    state_path=a.output/'supervisor-status.json';config_sha=sha(a.config)
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['config_sha256']!=config_sha or state['immutable_campaign_files']!=immutable:raise ValueError('Supervisor config/campaign changed; explicit new run required')
        if any(task['status']=='running' for task in state['tasks']):raise RuntimeError('Previous supervisor stopped with running owned child; audit recorded PIDs before restart')
    else:
        state=dict(schema='qawm-owned-formal-supervisor-v1',config_sha256=config_sha,immutable_campaign_files=immutable,
            pid=os.getpid(),started_at_utc=time.time(),phase='setup',targets=targets,
            tasks=[dict(**task,status='queued',counts=dict(grounding=0,H1=0,H5=0,H10=0),checkpoint=None,blocks=[]) for task in cfg['queue']])
    state['pid']=os.getpid();state['phase']='running';active={};stopping=False
    def stop_requested(*args):
        nonlocal stopping
        stopping=True;state['stop_requested']=True
    signal.signal(signal.SIGTERM,stop_requested);signal.signal(signal.SIGINT,stop_requested)
    def save():state['updated_at_utc']=time.time();write_json(state_path,state)
    def next_phase(task):
        return next((k for k in ('grounding','H1','H5','H10') if task['counts'][k]<targets[k]),None)
    def gpu_available(gpu):
        lock=Path(f'/opt/qawm-contact/leases/gpu{gpu}.lock').open('a+')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
            return not any(line.split(',')[0].strip()==uuid for line in apps.splitlines())
        except BlockingIOError:return False
        finally:lock.close()
    def binding_arguments(phase):
        args=[]
        for name in ('dataset','labels','quality'):
            item=cfg[name]
            if not Path(item['path']).is_file() or sha(item['path'])!=item['sha256']:raise ValueError('Frozen formal source missing/changed:'+name)
            args+=['--'+name,item['path'],'--'+name+'-sha',item['sha256']]
        extra=dict(cfg.get('joint_targets',{}))
        jf=cfg.get('joint_targets_file')
        if jf and Path(jf).is_file():extra.update(json.loads(Path(jf).read_text()))
        if phase!='grounding' and not all(extra.get(k) for k in ('events','reward')):return None
        # Grounding need not wait for these files; later-stage source binding
        # is frozen into the first actual joint checkpoint, not policy input.
        for key,flag in (('events','events'),('reward','reward-sidecar')):
            item=extra.get(key)
            if item and Path(item['path']).is_file():
                if sha(item['path'])!=item['sha256']:raise ValueError('Joint feedback SHA mismatch:'+key)
                args+=['--'+flag,item['path'],'--'+('events-sha' if key=='events' else 'reward-sha'),item['sha256']]
            elif phase!='grounding':return None
        return args
    try:
        save()
        if cfg.get('data_ready_file'):
            ready_path=Path(cfg['data_ready_file']);deadline=state['started_at_utc']+cfg['data_wait_max_seconds']
            while not stopping:
                if ready_path.is_file():
                    ready=json.loads(ready_path.read_text())
                    if ready.get('status')!='ready':raise ValueError('Data sentinel exists without actualready status')
                    if ready.get('episode_ids')!=protocol['data']['training']:raise ValueError('Sentinel formal episode IDs differ')
                    if ready.get('full_native_condition_sha256')!=cfg['full_native_condition_sha256']:raise ValueError('Sentinel physical condition differs')
                    binding_sha=sha(ready_path)
                    if state.get('ready_bindings_sha256') not in (None,binding_sha):raise ValueError('Ready bindings changed after pinning')
                    for name in ('dataset','labels','quality','events','reward'):
                        item=ready[name]
                        if not Path(item['path']).is_file() or sha(item['path'])!=item['sha256']:raise ValueError('Ready source missing/SHA mismatch:'+name)
                    cfg.update({name:ready[name] for name in ('dataset','labels','quality')})
                    cfg['joint_targets']=dict(events=ready['events'],reward=ready['reward'])
                    state.update(ready_bindings_sha256=binding_sha,ready_bindings=ready,phase='data_ready_verified');save();break
                failure_path=Path(cfg['data_status_file'])
                if failure_path.is_file():
                    dep=json.loads(failure_path.read_text());state['data_dependency_status']=dep
                    if dep.get('status') in ('needs_data','error','failed','timeout'):
                        state.update(phase='needs_data',complete=False,reason='Data dependency failed; no GPU/model optimizer launched');save();return
                if time.time()>=deadline:
                    state.update(phase='needs_data',complete=False,reason='Six-hour bounded data-readiness wait elapsed; no fallback dataset used');save();return
                state.update(phase='waiting_for_formal_data_no_GPU',data_ready_path=str(ready_path),
                    data_wait_remaining_s=max(0,deadline-time.time()),actual_optimizer_updates=0);save();time.sleep(15)
            if stopping:state.update(phase='stopped_by_owner',complete=False);save();return
        # A prior wait for joint targets may resume only after actual bindings
        # exist. Neural/physical no-progress tasks are NOT blindly retried.
        for task in state['tasks']:
            if task['status']=='needs_data' and binding_arguments(next_phase(task)) is not None:task['status']='queued'
        while True:
            # Reap owned workers; only their process groups may receive signals.
            for gpu,job in list(active.items()):
                child=job['process'];elapsed=time.monotonic()-job['started']
                if (stopping or elapsed>cfg['block_hard_seconds']) and child.poll() is None:
                    if not job.get('term_at'):
                        os.killpg(child.pid,signal.SIGTERM);job['term_at']=time.monotonic();job['receipt']['owned_TERM_sent']=True
                    elif time.monotonic()-job['term_at']>15:
                        os.killpg(child.pid,signal.SIGKILL);job['receipt']['owned_KILL_sent']=True
                code=child.poll()
                if code is None:
                    sp=job['folder']/'status.json'
                    if sp.exists():
                        try:job['receipt']['live_status']=json.loads(sp.read_text())
                        except (OSError,json.JSONDecodeError):pass
                    continue
                task=state['tasks'][job['index']];receipt=job['receipt'];receipt.update(exit_code=code,elapsed_s=elapsed,finished_at_utc=time.time())
                job['log'].close();cp=job['folder']/'checkpoint.pt';before=task['counts'].copy()
                if cp.is_file():
                    counts,child_protocol=counts_from_checkpoint(cp)
                    task['counts']=counts;task['checkpoint']=str(cp);receipt['checkpoint_sha256']=sha(cp)
                progressed=sum(task['counts'].values())>sum(before.values())
                sp=job['folder']/'status.json';cs=json.loads(sp.read_text()) if sp.exists() else {}
                receipt['final_status']=cs;receipt['actual_new_optimizer_updates']=sum(task['counts'].values())-sum(before.values())
                receipt['actual_optimizer_updates_not_yet_claimed']=receipt['actual_new_optimizer_updates']==0
                if next_phase(task) is None:task['status']='complete'
                elif cs.get('phase')=='failed':
                    text=cs.get('error','')
                    if 'GPU not idle' in text or 'Resource temporarily unavailable' in text:task['status']='queued'
                    elif 'not ready' in text or 'sidecar required' in text:task['status']='needs_data'
                    else:task['status']='failed';task['failure']=text
                elif progressed:task['status']='queued'
                else:task['status']='needs_data_or_readiness';task['no_progress_reason']=cs.get('stop_reason','Owned block made no actual optimizer progress; no budget reduction or empty retry')
                task.pop('owned_pid',None);del active[gpu];save()
            if not stopping:
                main_incomplete=any(t['variant']=='M0' and t['status']!='complete' for t in state['tasks'])
                for gpu in cfg['gpus']:
                    if gpu in active:continue
                    queue=[(i,t) for i,t in enumerate(state['tasks']) if t['status']=='queued' and (not main_incomplete or t['variant']=='M0')]
                    if not queue:continue
                    if not gpu_available(gpu):state['phase']='queued_for_external_GPU_owner';continue
                    index,task=queue[0];phase=next_phase(task)
                    bindings=binding_arguments(phase)
                    if bindings is None:task['status']='needs_data';task['no_progress_reason']='Joint event/reward bindings not yet frozen';save();continue
                    folder=a.output/f"{task['variant']}-seed{task['seed']}"/f"block-{len(task['blocks'])+1:04d}-{phase}"
                    folder.mkdir(parents=True,exist_ok=False)
                    argv=[cfg['python'],'-u',str(root/'train_full_joint.py'),
                        '--model-source',cfg['model_source'],'--model-source-sha',cfg['model_source_manifest_sha256'],
                        '--runtime',cfg['runtime'],'--runtime-sha',cfg['runtime_manifest_sha256'],
                        '--campaign',str(campaign),'--variant',task['variant'],'--variant-source',cfg['variant_source'],
                        '--variant-sha',cfg['variant_helper_sha256'],'--seed',str(task['seed']),
                        '--device','cuda','--gpu',str(gpu),'--phase','grounding' if phase=='grounding' else 'joint',
                        '--horizon','1' if phase=='grounding' else phase[1:],'--burn-in','3',
                        '--max-seconds',str(cfg['block_internal_seconds']),'--output',str(folder/'fit')]+bindings
                    if task['checkpoint']:argv+=['--resume',task['checkpoint']]
                    # Launcher and child have distinct output folders so the
                    # child can atomically create its fresh owned fit directory.
                    log=(folder/'worker.log').open('wb');env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
                    child=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    receipt=dict(phase=phase,gpu=gpu,pid=child.pid,started_at_utc=time.time(),argv=argv,
                        before_counts=task['counts'].copy(),folder=str(folder),actual_optimizer_updates_not_yet_claimed=True)
                    write_json(folder/'launch.json',receipt);task['blocks'].append(receipt);task['status']='running';task['owned_pid']=child.pid
                    active[gpu]=dict(process=child,started=time.monotonic(),folder=folder/'fit',index=index,receipt=receipt,log=log)
                    state['phase']='running';save()
            if not active:
                if stopping:state['phase']='stopped_by_owner';break
                if all(t['status']=='complete' for t in state['tasks']):state['phase']='complete';break
                main_incomplete=any(t['variant']=='M0' and t['status']!='complete' for t in state['tasks'])
                runnable=[t for t in state['tasks'] if t['status']=='queued' and (not main_incomplete or t['variant']=='M0')]
                if not runnable:state['phase']='needs_data_or_failed';break
            save();time.sleep(15)
        state['complete']=all(t['status']=='complete' for t in state['tasks']);save()
    finally:
        fcntl.flock(owner,fcntl.LOCK_UN);owner.close()


if __name__=='__main__':main()
