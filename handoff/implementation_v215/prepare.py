"""Separate development package. Never edits the live formal evaluation package."""
import hashlib
import json
import shutil
from pathlib import Path
D = Path(__file__).resolve().parent
S = D.parent

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    original = S/'package-bounded-graph-v213'
    assert sha(original/'source-manifest.json') == 'e83709821974e70ad33a5d37f72bd5a0cf5b31e771f3d55d9f0d1a501c2eb183'
    destination = D/('package-'+sha(D/'collection_budget.py')[:16])
    if not destination.exists():
        temp = D/(destination.name+'.building')
        shutil.copytree(original, temp, ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        manifest = json.loads((temp/'source-manifest.json').read_text())
        file = temp/'diagnostic_policy.py'
        text = file.read_text()
        anchor = 'from transport_horizon_allocator_v140 import HorizonSettings,install'
        assert text.count(anchor) == 1
        file.write_text(text.replace(anchor, 'from collection_budget import HorizonSettings,install'))
        shutil.copyfile(D/'collection_budget.py', temp/'collection_budget.py')
        for name in ('diagnostic_policy.py','collection_budget.py'):
            manifest['files'][name] = sha(temp/name)
        manifest['scope'] = 'QAT interim export and matched utility trials; no formal outcome claim'
        (temp/'source-manifest.json').write_text(json.dumps(manifest, indent=2))
        temp.rename(destination)
    # Reference executor already qualified by v214 on this separate GPU.
    plan = json.loads((S/'online-budget-v214/REPLAY_BINDINGS.json').read_text())
    old = Path(plan['package']['path']).resolve()
    def relocate(value):
        if isinstance(value,list):
            for item in value: relocate(item)
        if isinstance(value,dict):
            for item in value.values(): relocate(item)
            if isinstance(value.get('path'),str):
                p = Path(value['path']).resolve()
                if p == old or old in p.parents:
                    n = destination/p.relative_to(old)
                    value['path'] = str(n)
                    if 'sha256' in value:
                        value['sha256'] = sha(n/'source-manifest.json' if n.is_dir() else n)
    relocate(plan)
    plan['qat_deployment'] = json.loads((D/'QAT_BINDING.json').read_text())
    plan['qat_deployment']['current_runtime_amendment'] = 'v213 solver with old-teacher QAT178; development only'
    (D/'PLAN.json').write_text(json.dumps(plan, indent=2))

if __name__ == '__main__': main()
