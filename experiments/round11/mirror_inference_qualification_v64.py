"""Mirror byte-identical inference fixtures; never overwrite conflicting files."""
from pathlib import Path
import json,posixpath,shlex,time
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute,copy

HERE=Path(__file__).resolve().parent
DEST='/opt/qawm-contact/round11/inference-qualification-v64'


def save(**value):
    value.update(epoch=time.time());p=HERE/'INFERENCE_MIRROR_STATUS_V64.json'
    t=p.with_suffix('.pending');t.write_text(json.dumps(value,indent=2),encoding='utf8');t.replace(p)


def main():
    manifest=json.loads((HERE/'A100_INFERENCE_INPUT_MANIFEST_V63.json').read_text(encoding='utf8'))
    native=connection('219.223.181.7',25118);target=connection('10.103.9.37',50791)
    sn=native.open_sftp();st=target.open_sftp()
    try:
        mkdir(st,DEST)
        with st.open(DEST+'/INPUTS_FROM_NATIVE.json','w') as f:f.write(json.dumps(manifest,indent=2)+'\n')
        code=r'''from pathlib import Path
import hashlib,json,shutil
D=Path(ROOT);m=json.loads((D/'INPUTS_FROM_NATIVE.json').read_text());need=[];same=[];conflicts=[]
for name,record in m['items'].items():
 p=Path(name)
 if not p.exists():need.append(name)
 elif not p.is_file():conflicts.append(dict(path=name,reason='Existing non-file'))
 elif hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:conflicts.append(dict(path=name,reason='Existing different content'))
 else:same.append(name)
out=dict(need=need,already_identical=same,conflicts=conflicts,disk_free_bytes=shutil.disk_usage(D).free)
(D/'DESTINATION_PREFLIGHT.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))'''.replace('ROOT',repr(DEST))
        check=json.loads(execute(target,'python3 -c '+shlex.quote(code),120))
        (HERE/'INFERENCE_MIRROR_PREFLIGHT_V64.json').write_text(json.dumps(check,indent=2),encoding='utf8')
        if check['conflicts']:raise RuntimeError('Existing destination files differ; preserved: '+repr(check['conflicts'][:5]))
        if check['disk_free_bytes']<manifest['total_bytes']+1024**3:raise RuntimeError('Insufficient mirror capacity')
        copied=[];total=0;started=time.time()
        for index,name in enumerate(check['need'],1):
            expected=manifest['items'][name]
            actual=copy(sn,st,name,name)
            if actual!=expected['sha256']:raise RuntimeError('Transferred source changed:'+name)
            copied.append(name);total+=expected['size']
            if index%25==0 or index==len(check['need']):
                save(phase='copying_verified_public_inference_fixtures',copied=len(copied),required=len(check['need']),
                     copied_bytes=total,elapsed_s=time.time()-started)
                print(json.dumps(dict(copied=index,required=len(check['need']),MB=round(total/1e6,1))),flush=True)
        # Every existing and new byte is rechecked on the destination before a
        # future GPU worker can consume this mirror.
        code=r'''from pathlib import Path
import hashlib,json,time
D=Path(ROOT);m=json.loads((D/'INPUTS_FROM_NATIVE.json').read_text());bad=[]
for name,r in m['items'].items():
 p=Path(name)
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:bad.append(name)
if bad:raise RuntimeError('Mirror verification failed:'+repr(bad[:5]))
out=dict(schema='qawm-inference-input-mirror-v64',epoch=time.time(),files=len(m['items']),bytes=m['total_bytes'],
 public_observation_bytes=m['public_observation_bytes'],all_source_and_input_bytes_identical=True,
 CUDA_started=False,SDK_installed_or_started=False,optimizer_updates=0,formal_SR=None)
(D/'MIRROR_COMPLETE.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))'''.replace('ROOT',repr(DEST))
        result=json.loads(execute(target,'python3 -c '+shlex.quote(code),120))
        save(phase='complete',result=result,copied_this_run=len(copied),already_identical=len(check['already_identical']))
        print(json.dumps(result),flush=True)
    finally:
        sn.close();st.close();native.close();target.close()


if __name__=='__main__':main()
