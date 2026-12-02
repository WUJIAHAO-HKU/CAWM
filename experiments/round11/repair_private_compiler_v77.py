from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute,copy
import mirror_private_compiler_v75 as base

HERE=Path(__file__).resolve().parent
if __name__=='__main__':
 n=connection('219.223.181.7',25118);a=connection('10.103.9.37',50791);sn=n.open_sftp();sa=a.open_sftp()
 try:
  extra=[]
  for path in ['/lib/x86_64-linux-gnu/libgcc_s.so.1','/usr/lib/x86_64-linux-gnu/libstdc++.so.6']:
   target=base.A+'/root'+path
   try:sa.stat(target);raise RuntimeError('Unexpected existing dependency: '+target)
   except FileNotFoundError:pass
   digest=copy(sn,sa,path,target);extra.append(dict(source=path,target=target,sha256=digest))
  with sa.open(base.A+'/EXTRA_LINKER_DEPENDENCIES_V77.json','w') as f:f.write(json.dumps(extra,indent=2)+'\n')
  tail=base.RESTORE[base.RESTORE.index('for name,compiler,text,flags,function in ['):]
  tail=tail.replace("schema='qawm-private-mirrored-toolchain-v75'","schema='qawm-private-mirrored-toolchain-v77'")
  tail=tail.replace("source_packages=source['packages'],all_mirrored_file_hashes_match=True,","source_packages=source['packages'],additional_linker_dependencies=extra,all_mirrored_file_hashes_match=True,")
  head='from pathlib import Path\nimport ctypes,hashlib,json,subprocess,time\nD=Path('+repr(base.A)+');root=D/"root";wrappers=D/"bin"\nsource=json.loads((D/"SOURCE_READY.json").read_text());extra=json.loads((D/"EXTRA_LINKER_DEPENDENCIES_V77.json").read_text())\nassert not (D/"READY.json").exists()\nfor item in extra:assert hashlib.sha256(Path(item["target"]).read_bytes()).hexdigest()==item["sha256"]\n'
  code=head+tail;compile(code,'complete-private-compiler-smokes-v77','exec')
  result=json.loads(execute(a,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(code),180))
 finally:sn.close();sa.close();n.close();a.close()
 (HERE/'PRIVATE_COMPILER_READY_V77.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
