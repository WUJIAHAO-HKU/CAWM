"""Use A3's GPU only after the owned training and its CUDA worker exit."""
from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback

D=Path(__file__).resolve().parent
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2')
PY='/opt/qawm-contact/envs/train/bin/python'


def save(**value):
    value.update(pid=os.getpid(),epoch=time.time(),formal_SR=None)
    p=D/'OWNER_STATUS.pending';p.write_text(json.dumps(value,indent=2)+'\n');p.replace(D/'OWNER_STATUS.json')


def main():
    child=None;lease=None
    try:
        binding=json.loads((D/'SOURCE_BINDING.json').read_text())
        for name,digest in binding['files'].items():
            if hashlib.sha256((D/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen qualification file changed:'+name)
        manifest=Path('/opt/qawm-contact/round11/inference-qualification-v64/MIRROR_COMPLETE.json')
        assert json.loads(manifest.read_text())['all_source_and_input_bytes_identical']
        until=time.time()+6*86400
        while time.time()<until:
            status=json.loads((N/'OWNER_GPU0.json').read_text());proc=Path('/proc')/str(status['pid'])/'cmdline'
            if status.get('phase')!='all_assigned_fixed10_variants_trained' or (proc.exists() and b'training_owner' in proc.read_bytes()):
                save(phase='waiting_A3_complete',actual_completed_updates=status.get('actual_completed_updates'));time.sleep(20);continue
            lease=Path('/opt/qawm-contact/leases/gpu0.lock').open('a+')
            try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:lease.close();lease=None;save(phase='waiting_GPU0_lease');time.sleep(20);continue
            uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            if any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):
                fcntl.flock(lease,fcntl.LOCK_UN);lease.close();lease=None;save(phase='waiting_owned_GPU0_worker_exit');time.sleep(20);continue
            break
        if lease is None:raise RuntimeError('Bounded A100 queue expired')
        for tag,device in [('CPU','cpu'),('GPU','cuda:0')]:
            result=D/(tag+'_RESULT.json')
            if result.exists():raise RuntimeError('Existing qualification output preserved; explicit review required')
            command=[PY,str(D/'qualify_inference_parallel_v64.py'),'--root',str(D),'--device',device]
            env=dict(os.environ,PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src',
                     CUDA_VISIBLE_DEVICES='' if device=='cpu' else '0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     QAWM_INFERENCE_QUALIFICATION_LEASE_FD=str(lease.fileno()))
            log=(D/(tag+'.log')).open('ab')
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                cwd='/opt/qawm-contact',pass_fds=(lease.fileno(),),start_new_session=True)
            save(phase=tag+'_complete_model_comparison_running',worker_pid=child.pid)
            try:code=child.wait(timeout=3700)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=60);raise RuntimeError('Owned qualification exceeded its bound')
            finally:log.close()
            child=None
            if code or not json.loads(result.read_text()).get('all_forward_tensors_bitwise_equal'):
                raise RuntimeError('Complete-model numerical comparison failed:'+tag)
        save(phase='all_CPU_GPU_prediction_comparisons_complete',native_evaluation_source_not_changed=True)
    except BaseException as error:
        save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()


if __name__=='__main__':main()
