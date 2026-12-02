"""CPU comparison first, then queue an isolated GPU numerical comparison."""
from pathlib import Path
import json,os,signal,subprocess,time,traceback

HERE=Path(__file__).resolve().parent
S=HERE.parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'


def save(**value):
    value.update(pid=os.getpid(),epoch=time.time(),formal_SR=None)
    p=HERE/'OWNER_STATUS.pending';p.write_text(json.dumps(value,indent=2)+'\n');p.replace(HERE/'OWNER_STATUS.json')


if __name__=='__main__':
    child=None
    try:
        env=os.environ.copy();previous=json.loads((S/'EVALUATION_STATUS.json').read_text())
        pid=previous['pid'];proc=Path('/proc')/str(pid)
        if (proc/'cmdline').exists() and b'evaluation_owner' in (proc/'cmdline').read_bytes():
            for field in (proc/'environ').read_bytes().split(b'\0'):
                if b'=' in field:
                    k,v=field.split(b'=',1);env[k.decode()]=v.decode()
        for device,tag,bound in [('cpu','CPU',1900),('cuda:0','GPU',6*86400+1900)]:
            result=HERE/(tag+'_RESULT.json')
            if result.exists():raise RuntimeError('Preserve an existing qualification result; no silent rerun')
            command=[PY,str(HERE/'qualify_deferred_residual_v57.py'),'--root',str(HERE),'--device',device]
            log=(HERE/(tag+'.log')).open('ab')
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                cwd='/opt/data/private/qawm_assembly',env=dict(env,CUDA_VISIBLE_DEVICES='' if device=='cpu' else '0'),start_new_session=True)
            save(phase='actual_'+tag+'_numerical_comparison',worker_pid=child.pid)
            try:code=child.wait(timeout=bound)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=60)
                raise RuntimeError('Owned numerical comparison exceeded its bound')
            finally:log.close()
            child=None
            if code:raise RuntimeError('Numerical comparison failed; inspect '+tag+'.log')
            if not json.loads(result.read_text()).get('all_forward_tensors_bitwise_equal'):
                raise RuntimeError('Actual complete full-model predictions disagree')
        save(phase='CPU_and_GPU_forward_comparisons_complete',candidate_automatically_deployed=False,
             future_matched_execution_profile_review_required=True)
    except BaseException as exc:
        save(phase='requires_repair',error=repr(exc),traceback=traceback.format_exc())
        raise
