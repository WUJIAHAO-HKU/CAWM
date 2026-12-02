"""Persistent CPU queue: completed fixed models -> actual reserved evaluations.

Uses OpenSSH + an environment-only askpass helper; no password is serialized.
No Torch/CUDA/SDK import in the dispatcher. One remote owned stage at a time.
"""
import argparse,copy,fcntl,hashlib,json,os,shlex,shutil,subprocess,tarfile,time
from pathlib import Path
from evaluation_contract import PHASE_BUDGET,atomic_json,sha


class NativeTransport:
    def __init__(self,cfg):
        self.cfg=cfg;self.env=dict(os.environ,SSH_ASKPASS=cfg['askpass'],SSH_ASKPASS_REQUIRE='force',DISPLAY=':0')
        if not self.env.get('QAWM_SSH_PASSWORD'):raise RuntimeError('Native credential must be supplied through process environment')
        self.options=['-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+cfg['known_hosts'],'-o','ConnectTimeout=15','-o','NumberOfPasswordPrompts=1']
    def command(self,command,timeout=30,check=True):
        result=subprocess.run(['ssh','-p',str(self.cfg['port']),*self.options,self.cfg['host'],command],
            env=self.env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout,start_new_session=True)
        if check and result.returncode:raise RuntimeError('Native command failed:'+result.stderr[-2000:])
        return result
    def put(self,source,target):
        self.command('mkdir -p '+shlex.quote(str(Path(target).parent)))
        result=subprocess.run(['scp','-q','-P',str(self.cfg['port']),*self.options,str(source),self.cfg['host']+':'+target],
            env=self.env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=600,start_new_session=True)
        if result.returncode:raise RuntimeError('Native source transfer failed:'+result.stderr[-2000:])
    def json(self,path):
        result=self.command('cat '+shlex.quote(path),check=False)
        return json.loads(result.stdout) if result.returncode==0 else None
    def idle(self,lock):
        command='flock -n '+shlex.quote(lock)+" sh -c 'test -z \"$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)\"'"
        return self.command(command,check=False).returncode==0


def manifest_files(folder,filename='source-manifest.json'):
    folder=Path(folder);doc=json.loads((folder/filename).read_text());result=[folder/filename]
    for name,digest in doc['files'].items():
        file=(folder/name).resolve()
        if not file.is_relative_to(folder.resolve()) or sha(file)!=digest:raise ValueError('Frozen source changed:'+name)
        result.append(file)
    return result


def ready_files(binding):
    file=Path(binding);ready=json.loads(file.read_text());result=[file]
    for key in ('dataset','labels','quality','events'):
        item=ready[key];manifest=Path(item['path'])
        if sha(manifest)!=item['sha256']:raise ValueError('Independent ready binding changed:'+key)
        result.append(manifest);doc=json.loads(manifest.read_text())
        for e in doc['episodes']:
            for name,digest in [('shard','sha256'),('measurement_cache','measurement_cache_sha256'),('report','report_sha256')]:
                if name in e:
                    target=(manifest.parent/e[name]).resolve()
                    if not target.is_relative_to(manifest.parent.resolve()) or sha(target)!=e[digest]:raise ValueError('Independent data source changed')
                    result.append(target)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cfg=json.loads(a.config.read_text());out=a.output;out.mkdir(parents=True,exist_ok=True)
    if sha(Path(__file__).parent/'source-manifest.json')!=cfg['evaluation_source_sha256']:
        raise ValueError('Dispatcher source manifest differs from frozen config')
    owner=(out/'dispatcher.lock').open('a+');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    transport=NativeTransport(cfg['native']);statepath=out/'status.json'
    state=json.loads(statepath.read_text()) if statepath.is_file() else dict(schema='qawm-persistent-independent-evaluation-dispatcher-v1',packages={},actual_evaluation_episodes=0)
    state.update(PID=os.getpid(),CPU_only=True,GPU_acquired=False,SDK_started_by_dispatcher=False,deadline_epoch=cfg['deadline_epoch'])
    def save(phase,**kw):state.update(phase=phase,updated_epoch=time.time(),**kw);atomic_json(statepath,state)
    remote_root=cfg['native']['root'];mirror=remote_root+'/mirror'
    def target(path):
        path=Path(path).resolve();prefix=Path('/opt/qawm-contact')
        if not path.is_relative_to(prefix):raise ValueError('Mirror source outside intended project:'+str(path))
        return mirror+'/'+path.relative_to(prefix).as_posix()
    def bundle(files,label):
        unique=sorted(set(Path(p).resolve() for p in files));archive=out/(label+'.tar.gz')
        with tarfile.open(archive,'w:gz') as tar:
            for file in unique:tar.add(file,arcname=Path(target(file)).relative_to(mirror).as_posix(),recursive=False)
        remote=remote_root+'/'+archive.name;transport.put(archive,remote)
        transport.command('mkdir -p '+shlex.quote(mirror)+' && tar -xzf '+shlex.quote(remote)+' -C '+shlex.quote(mirror),timeout=120)
    def remap(obj):
        if isinstance(obj,dict):return {k:remap(v) for k,v in obj.items()}
        if isinstance(obj,list):return [remap(v) for v in obj]
        if isinstance(obj,str) and obj.startswith('/opt/qawm-contact/'):return target(obj)
        return obj
    def execute(stage,planfile,folder):
        py=cfg['native']['SDK_python'] if stage in ('validation','final_test') else cfg['native']['torch_python']
        script={'qualify':'qualification_worker.py','backend':'backend_gate.py','prediction':'prediction_worker.py'}.get(stage,'run_independent_evaluation.py')
        args=[py,'-u',target(Path(cfg['evaluation_source'])/script),'--plan',planfile,'--output',folder]
        if stage in ('validation','final_test'):args+=['--execute','--mode','closed_loop','--gpu','0']
        prefix=''
        if stage not in ('validation','final_test'):prefix='flock -n '+shlex.quote(cfg['native_queue_lock'])+' '
        env='env CUDA_VISIBLE_DEVICES=0 QAWM_EVALUATION_LEASE_OWNER=1 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 '
        command=prefix+env+shlex.join(args)
        prelude='cd '+shlex.quote(cfg['native']['project'])+'; source scripts/local_runtime.sh; source scripts/activate_graphics.sh; export LD_LIBRARY_PATH='+shlex.quote(cfg['native']['project']+'/Mini/training/graphics')+':${LD_LIBRARY_PATH}; '
        # Every remote job is owned/bounded; interrupted attempts remain recorded.
        wrapper='mkdir -p '+shlex.quote(folder)+'; timeout --signal=TERM --kill-after=30 '+str(cfg['stage_hard_seconds'])+' bash -lc '+shlex.quote(prelude+'exec '+command)
        result=transport.command(wrapper,timeout=cfg['stage_hard_seconds']+90,check=False)
        (out/'last-remote-stdout.log').write_text(result.stdout);(out/'last-remote-stderr.log').write_text(result.stderr)
        return result.returncode,transport.json(folder+'/status.json')
    save('waiting_for_completed_fixed_budget_models_no_GPU')
    while time.time()<cfg['deadline_epoch']:
        if (out/'STOP_REQUESTED.json').exists():save('stopped_at_owner_request');return
        try:
            status_path=Path(cfg['float_status'])
            if not status_path.is_file():save('waiting_for_formal_supervisor_no_GPU');time.sleep(cfg['poll_seconds']);continue
            main=json.loads(status_path.read_text());tasks=main['tasks'];progress=False
            for task in tasks:
                key=task['variant']+'-seed'+str(task['seed'])
                entry=state['packages'].setdefault(key,dict(variant=task['variant'],seed=task['seed'],stage='await_complete_teacher'))
                if entry['stage'] in ('complete','failed_owned_stage'):continue
                if task['status']!='complete' or task['counts']!=PHASE_BUDGET:continue
                checkpoint=Path(task['checkpoint']);digest=sha(checkpoint)
                actual=next((r.get('checkpoint_sha256') for r in reversed(task['blocks']) if r.get('checkpoint_sha256')),None)
                if actual!=digest:raise ValueError('Completed model checkpoint receipt differs')
                # No real qualification: wait for both real reserved sources and actual condition evidence.
                needs=[k for k in ('validation_ready','validation_condition_receipt') if not Path(cfg[k]).is_file()]
                if needs:entry.update(stage='await_independent_validation_receipts',missing=needs);continue
                inputs=hashlib.sha256(json.dumps(dict(checkpoint=digest,validation=sha(cfg['validation_ready']),
                    condition=sha(cfg['validation_condition_receipt']),prediction=sha(cfg['prediction_ready']) if Path(cfg['prediction_ready']).is_file() else None),sort_keys=True).encode()).hexdigest()
                if entry.get('stage') in ('needs_qualification','needs_backend_qualification') and entry.get('last_inputs_sha256')==inputs:
                    continue  # Same frozen failed qualification is evidence, not a retry/search loop.
                if not transport.idle(cfg['native_queue_lock']):
                    save('queued_behind_native_GPU_owner_no_GPU',selected_package=key);break
                plan=json.loads(Path(cfg['validation_template']).read_text());plan.update(variant=task['variant'],fitting_seed=task['seed'])
                plan['checkpoint']=dict(path=str(checkpoint),sha256=digest)
                plan['train_dataset']=main['ready_bindings']['dataset']
                logs=[]
                for block in task['blocks']:
                    argv=block['argv'];folder=Path(argv[argv.index('--output')+1]);file=folder/'training.jsonl'
                    if file.is_file():logs.append(dict(path=str(file),sha256=sha(file)))
                plan['training_evidence_logs']=logs
                for k in ('validation_ready','validation_condition_receipt'):
                    plan[k]=dict(path=cfg[k],sha256=sha(cfg[k]))
                if Path(cfg['prediction_ready']).is_file():plan['prediction_ready']=dict(path=cfg['prediction_ready'],sha256=sha(cfg['prediction_ready']))
                stage=entry.get('next_stage','qualify');entry.update(checkpoint_sha256=digest,stage=stage)
                files=[checkpoint]+[Path(x['path']) for x in logs]
                for folder,manifest in cfg['source_folders']:files+=manifest_files(folder,manifest)
                files+= [Path(x) for x in cfg['extra_source_files']]
                files+=ready_files(cfg['validation_ready']);files.append(Path(cfg['validation_condition_receipt']))
                if Path(cfg['prediction_ready']).is_file():files+=ready_files(cfg['prediction_ready'])
                if entry.get('mirrored_inputs_sha256')!=inputs:
                    bundle(files,key+'-sources');entry['mirrored_inputs_sha256']=inputs
                def rewrite_ready(binding):
                    source=Path(binding['path']);data=remap(json.loads(source.read_text()))
                    temporary=out/(key+'-'+source.name.replace('.json','')+'-native.json');atomic_json(temporary,data)
                    dest=remote_root+'/packages/'+key+'/'+temporary.name;transport.put(temporary,dest)
                    return dict(path=dest,sha256=sha(temporary))
                native_plan=remap(plan);native_plan['validation_ready']=rewrite_ready(plan['validation_ready'])
                if Path(cfg['prediction_ready']).is_file():native_plan['prediction_ready']=rewrite_ready(plan['prediction_ready'])
                package_root=remote_root+'/packages/'+key
                qual=transport.json(package_root+'/qualify/qualification.json')
                if stage!='qualify':
                    if not qual or qual.get('phase')!='qualified':entry['next_stage']='qualify';continue
                    qpath=package_root+'/qualify/qualification.json'
                    native_plan['qualification']=dict(path=qpath,sha256=transport.command('sha256sum '+shlex.quote(qpath)).stdout.split()[0])
                if stage=='prediction' and not Path(cfg['prediction_ready']).is_file():entry.update(stage='await_prediction_data');continue
                if stage=='final_test':
                    native_plan['split']='final_test';native_plan['episode_seeds']=json.loads(Path(cfg['final_template']).read_text())['episode_seeds']
                    # Receipt is derived solely from real validation of the fixed-budget checkpoint; never chooses a fitting seed.
                    selected=dict(checkpoint_sha256=digest,sensor_contract_sha256=plan['sensor_contract']['sha256'],
                       test_outcomes_used=False,selection='fixed complete budget; no SR-based checkpoint/seed selection',validation_qualification_sha256=native_plan['qualification']['sha256'])
                    sel=out/(key+'-selection.json');atomic_json(sel,selected);dest=package_root+'/selection.json';transport.put(sel,dest)
                    native_plan['selection_receipt']=dict(path=dest,sha256=sha(sel))
                    qfinal=dict(qual,scope='formal_final_test',validation_qualification_source_sha256=native_plan['qualification']['sha256'],test_outcomes_used=False)
                    qfile=out/(key+'-final-qualification.json');atomic_json(qfile,qfinal);qd=package_root+'/final-qualification.json';transport.put(qfile,qd)
                    native_plan['qualification']=dict(path=qd,sha256=sha(qfile))
                planfile=out/(key+'-'+stage+'-plan.json');atomic_json(planfile,native_plan);rp=package_root+'/'+planfile.name;transport.put(planfile,rp)
                save('owned_native_stage_running',selected_package=key,remote_stage=stage,SDK_in_remote_child_only=stage in ('validation','final_test'))
                entry['last_inputs_sha256']=inputs
                code,result=execute(stage,rp,package_root+'/'+stage);entry['last_stage_status']=result;entry['last_exit_code']=code
                if stage in ('validation','final_test') and result and result.get('summary'):
                    entry.setdefault('actual_attempts_by_stage',{})[stage]=result['summary'].get('actual_attempts',0)
                    state['actual_evaluation_episodes']=sum(sum(e.get('actual_attempts_by_stage',{}).values()) for e in state['packages'].values())
                if result and result.get('phase') in ('needs_qualification','needs_backend_qualification'):
                    entry.update(stage=result['phase'],next_stage=stage);continue
                if code:
                    entry.update(stage='failed_owned_stage',reason='Preserved actual failure; no blind rerun');continue
                completed=result and (result.get('phase')=='complete' or result.get('complete') is True)
                if not completed:
                    entry.update(next_stage=stage,stage='partial_owned_stage_resume_pending');progress=True;break
                sequence=['qualify','backend','validation','prediction','final_test'];index=sequence.index(stage)
                entry['next_stage']=sequence[index+1] if index+1<len(sequence) else 'complete'
                entry['stage']=entry['next_stage'];progress=True;break
            if all(x.get('stage')=='complete' for x in state['packages'].values()) and len(state['packages'])==12:
                save('complete_all12_fixed_packages');return
            save('waiting_or_queued_no_GPU',formal_checkpoint_progress={k:v['stage'] for k,v in state['packages'].items()})
        except Exception as error:save('needs_dependency_or_transport',error=repr(error))
        time.sleep(1 if progress else cfg['poll_seconds'])
    save('bounded_dispatcher_needs_resume',complete=False)


if __name__=='__main__':main()
