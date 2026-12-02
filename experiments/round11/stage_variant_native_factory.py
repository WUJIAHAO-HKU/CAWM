"""Copy an actual fixed A2 milestone and qualify its inference constructor."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact';T=B+'/round11/matched-contact-campaign-v5-visual-reference'
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/variant-native-factory-v1'
a=connection('10.103.9.37',50791);c=connection('219.223.181.7',25118);s=a.open_sftp();t=c.open_sftp()
try:
    try:t.stat(D)
    except IOError:mkdir(t,D+'/A2-H5')
    else:raise RuntimeError('Preserve existing variant constructor evidence')
    code="from pathlib import Path;import torch,json,hashlib;p=Path(%r);x=torch.load(p,map_location='cpu',weights_only=True);assert x['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0);assert x['training_protocol']['variant_id']=='A2';print(json.dumps(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),phase_updates=x['resume']['phase_updates'],actual_variant='A2')))"%(T+'/runs/A2/seed0/H5/checkpoint.pt')
    source=json.loads(execute(a,"env CUDA_VISIBLE_DEVICES='' "+B+'/envs/train/bin/python -c '+shlex.quote(code),timeout=45))
    digest=hashlib.sha256()
    with s.open(source['path'],'rb') as f,t.open(D+'/A2-H5/checkpoint.pt.pending','wb') as out:
        out.set_pipelined(True)
        while True:
            block=f.read(1024*1024)
            if not block:break
            digest.update(block);out.write(block)
    assert digest.hexdigest()==source['sha256'];t.posix_rename(D+'/A2-H5/checkpoint.pt.pending',D+'/A2-H5/checkpoint.pt')
    files={}
    for name in ['variant_inference_factory.py','check_variant_native_restore_cpu.py']:
        raw=(HERE/name).read_bytes();compile(raw,name,'exec')
        with t.open(D+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    helper=R+'/inference-transfer/formal-main-campaign-v1_ablation_variants.py'
    binding=dict(actual_A2_checkpoint=source,variant_helper=dict(path=helper,sha256=hashlib.sha256(t.open(helper,'rb').read()).hexdigest()),
        native_plan=R+'/intermediate-M0-H5-complete-native-v27-observable-MPPI/plan.json',
        public_observation=R+'/intermediate-M0-H5-complete-native-v26-feasible-MPPI/seed202610902/public-observation-000.pt')
    for name,value in [('BINDINGS.json',binding),('SOURCE_MANIFEST.json',dict(files=files))]:
        with t.open(D+'/'+name,'w') as f:f.write(json.dumps(value,indent=2))
    code="from pathlib import Path;import subprocess,json,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'check_variant_native_restore_cpu.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=(D/'CPU-check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D),actual_A2_checkpoint=%r);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python',source)
    result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'VARIANT_NATIVE_FACTORY_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();t.close();a.close();c.close()
