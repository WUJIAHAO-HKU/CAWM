"""Use the unchanged reference CPU trainer after the wrapper mkdir collision."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
from start_additional_seed_cpu_grounding import OWNER

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact';T=B+'/round11/matched-contact-campaign-v5-visual-reference'
D=B+'/round11/additional-seeds-CPU-grounding-v2'

def main():
    c=connection('10.103.9.37',50791);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,os
B=Path(%r);T=Path(%r);D=Path(%r);old=B/'round11/additional-seeds-CPU-grounding-v1'
status=json.loads((old/'STATUS.json').read_text());assert status['phase']=='CPU_grounding_cohort_stopped'
config=json.loads((old/'CONFIG.json').read_text())
if D.exists():raise RuntimeError('Preserve previous reference CPU bootstrap')
for proc in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[v.decode() for v in proc.read_bytes().split(b'\0') if v]
 except (OSError,UnicodeDecodeError):continue
 if str(old/'run_CPU_grounding_owner.py') in args:raise RuntimeError('Previous CPU owner is still live')
 for job in config['jobs']:
  path=str(T/'runs'/job['variant']/('seed'+str(job['seed']))/'grounding')
  if path in args:raise RuntimeError('Previous CPU worker is still live')
archives=[]
for job in config['jobs']:
 parent=T/'runs'/job['variant']/('seed'+str(job['seed']));out=parent/'grounding';target=parent/'grounding-bootstrap-output-collision-v1'
 assert out.resolve().parent==parent.resolve() and (T/'runs').resolve() in parent.resolve().parents
 assert out.is_dir() and not (out/'checkpoint.pt').exists() and not (out/'status.json').exists()
 assert not target.exists()
 out.rename(target);archives.append(dict(variant=job['variant'],seed=job['seed'],path=str(target),actual_optimizer_updates=0))
D.mkdir();config.update(schema='qawm-additional-seed-reference-CPU-grounding-v2',
 bootstrap_repair='Call the identical frozen scientific trainer directly on CPU. The CUDA execution wrapper creates its diagnostic directory before the fresh trainer mkdir; no model was initialized and no update occurred in that failed bootstrap.',
 CPU_numerical_execution='reference tensor/autograd path; no CUDA graph or GPU context. Shared neural architecture, objectives, labels, B16 and5000 grounding updates unchanged.',
 failed_bootstraps_preserved=archives,GPU_training_sources_or_processes_changed=False)
(D/'CONFIG.json').write_text(json.dumps(config,indent=2));print(json.dumps(dict(root=str(D),archives=archives)))
'''%(B,T,D)
        evidence=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
        anchor="str(B/'envs/train/bin/python'),'-u',str(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py'),\n     str(T/'source/train_full_joint.py')"
        assert OWNER.count(anchor)==1
        source=OWNER.replace(anchor,"str(B/'envs/train/bin/python'),'-u',str(T/'source/train_full_joint.py')",1)
        compile(source,'run_CPU_grounding_owner.py','exec')
        with s.open(D+'/run_CPU_grounding_owner.py','w') as f:f.write(source)
        with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={'run_CPU_grounding_owner.py':hashlib.sha256(source.encode()).hexdigest()}),indent=2))
        code="from pathlib import Path;import subprocess,json,time;D=Path(%r);p=subprocess.Popen(['python3','-u',str(D/'run_CPU_grounding_owner.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),GPU_jobs_started=0);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%D
        deployment=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'ADDITIONAL_SEED_CPU_GROUNDING_V2_DEPLOY.json').write_text(json.dumps(dict(deployment=deployment,failed_bootstrap=evidence),indent=2),encoding='utf-8')
        print(json.dumps(deployment))
    finally:s.close();c.close()

if __name__=='__main__':main()
