"""Create a separate deployment; the registered v213 job never reads these files."""
import argparse,hashlib,json,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
S=D.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(reference_kernel=False):
    old=S/'package-bounded-graph-v213'
    src_sha='e83709821974e70ad33a5d37f72bd5a0cf5b31e771f3d55d9f0d1a501c2eb183'
    assert sha(old/'source-manifest.json')==src_sha
    dst=D/('package-'+sha(D/'joint_budget.py')[:16])
    if not dst.exists():
        temp=D/(dst.name+'.build')
        shutil.copytree(old,temp,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        m=json.loads((temp/'source-manifest.json').read_text())
        p=temp/'diagnostic_policy.py';code=p.read_text()
        old_import='from transport_horizon_allocator_v140 import HorizonSettings,install'
        assert code.count(old_import)==1
        p.write_text(code.replace(old_import,'from joint_budget import HorizonSettings,install'))
        shutil.copyfile(D/'joint_budget.py',temp/'joint_budget.py')
        m['files'].update({n:sha(temp/n) for n in ('diagnostic_policy.py','joint_budget.py')})
        m['online_budget']={'parent_package_sha256':src_sha,'scope':'development replay only'}
        (temp/'source-manifest.json').write_text(json.dumps(m,indent=2))
        temp.rename(dst)
    parent=S/'jobs/M0-frozen-current-v213-final_test-H10/plan.json'
    v=json.loads(parent.read_text())
    def relocate(value):
        if isinstance(value,list):
            for child in value:relocate(child)
        if isinstance(value,dict):
            for child in value.values():relocate(child)
            if isinstance(value.get('path'),str):
                path=Path(value['path']).resolve()
                if path==old or old in path.parents:
                    rebound=dst/path.relative_to(old)
                    value['path']=str(rebound)
                    if 'sha256' in value:value['sha256']=sha(rebound/'source-manifest.json' if rebound.is_dir() else rebound)
    relocate(v)
    v['online_budget_development']={'parent_plan_sha256':sha(parent),'development_only':True}
    if reference_kernel:
        binding=v['inference_executor_contract']
        source=Path(binding['path'])
        assert sha(source)==binding['sha256']
        spec=json.loads(source.read_text())
        spec['fused_original_tiny_QP_enabled']=False
        target=D/'REFERENCE_KERNEL_CONTRACT.json'
        target.write_text(json.dumps(spec,indent=2))
        v['inference_executor_contract']=dict(path=str(target),sha256=sha(target))
        v['online_budget_development']['physics_backend']='unfused original on separate GPU'
    (D/'REPLAY_BINDINGS.json').write_text(json.dumps(v,indent=2))
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--reference-kernel',action='store_true')
    main(args.parse_args().reference_kernel)

