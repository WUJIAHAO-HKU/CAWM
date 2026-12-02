"""Mirror installed Ubuntu20 toolchain files to a private sysroot; change no host packages."""
from pathlib import Path
import json,shlex,time
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute,copy

HERE=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/compiler-mirror-v75'
A='/opt/qawm-contact/tools/private-native-compiler-v75'
PREPARE=r'''
from pathlib import Path
import hashlib,json,os,re,subprocess,tarfile,time
D=Path(DIR);D.mkdir(exist_ok=True)
assert not (D/'READY.json').exists(),'Inspect existing artifact rather than rebuild'
packages=['gcc-9','g++-9','cpp-9','libgcc-9-dev','libstdc++-9-dev','libc6-dev','linux-libc-dev','binutils','binutils-x86-64-linux-gnu','binutils-common']
files=set();versions={}
for name in packages:
 versions[name]=subprocess.check_output(['dpkg-query','-W','-f=${Version}',name],text=True)
 for line in subprocess.check_output(['dpkg-query','-L',name],text=True).splitlines():
  p=Path(line)
  if p.is_file():files.add(str(p))
required=['/usr/bin/x86_64-linux-gnu-gcc-9','/usr/bin/x86_64-linux-gnu-g++-9','/usr/bin/x86_64-linux-gnu-as','/usr/bin/x86_64-linux-gnu-ld.bfd',
 '/usr/lib/gcc/x86_64-linux-gnu/9/cc1','/usr/lib/gcc/x86_64-linux-gnu/9/cc1plus','/usr/lib/gcc/x86_64-linux-gnu/9/collect2']
for name in required:
 assert Path(name).is_file(),name;files.add(name)
 out=subprocess.check_output(['ldd',name],text=True)
 files.update(x for x in re.findall(r'(/[A-Za-z0-9_./+:-]+)',out) if Path(x).is_file())
for name in ['libc.so.6','libm.so.6','libmvec.so.1','libpthread.so.0','libdl.so.2','librt.so.1','libutil.so.1','libresolv.so.2','libgcc_s.so.1']:
 p=Path('/lib/x86_64-linux-gnu')/name;assert p.is_file();files.add(str(p))
files.add('/usr/lib/x86_64-linux-gnu/libstdc++.so.6')
# Explicitly preserve the linker-script targets and ELF interpreter inside the private sysroot.
for name in ['/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2','/lib64/ld-linux-x86-64.so.2']:
 if Path(name).is_file():files.add(name)
inventory={name:dict(size=Path(name).stat().st_size,sha256=hashlib.sha256(Path(name).read_bytes()).hexdigest()) for name in sorted(files)}
archive=D/'toolchain.tar.gz'
with tarfile.open(archive,'w:gz',dereference=True,compresslevel=1) as tar:
 for name in sorted(files):
  assert name.startswith(('/usr/','/lib/','/lib64/'));tar.add(name,arcname=name.lstrip('/'),recursive=False)
v=dict(schema='qawm-private-installed-toolchain-source-v75',epoch=time.time(),packages=versions,
 glibc=subprocess.check_output(['getconf','GNU_LIBC_VERSION'],text=True).strip(),files=inventory,
 archive=dict(path=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size),
 system_files_changed=False,source='Existing native Ubuntu20 installed compiler/development packages and required shared libraries')
(D/'READY.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({k:v[k] for k in ['schema','packages','glibc','archive','system_files_changed']}))
'''
RESTORE=r'''
from pathlib import Path
import ctypes,hashlib,json,os,subprocess,tarfile,time
D=Path(DIR);root=D/'root';archive=D/'toolchain.tar.gz'
assert not (D/'READY.json').exists(),'Preserve an existing toolchain qualification'
source=json.loads((D/'SOURCE_READY.json').read_text());assert hashlib.sha256(archive.read_bytes()).hexdigest()==source['archive']['sha256']
root.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as tar:
 members=tar.getmembers()
 for m in members:
  p=Path(m.name);assert m.isreg() and not p.is_absolute() and '..' not in p.parts
 tar.extractall(root,members=members)
for name,info in source['files'].items():
 p=root/name.lstrip('/');assert hashlib.sha256(p.read_bytes()).hexdigest()==info['sha256'],name
wrappers=D/'bin';wrappers.mkdir()
for name,program in [('gcc','gcc'),('g++','g++')]:
 wrapper=wrappers/name;driver=root/'usr/bin'/('x86_64-linux-gnu-'+program+'-9')
 wrapper.write_text('#!/usr/bin/python3\nimport os,subprocess,sys\nroot='+repr(str(root))+'\n'
  'env=dict(os.environ)\nenv["PATH"]=root+"/usr/bin:"+env.get("PATH","")\n'
  'env["GCC_EXEC_PREFIX"]=root+"/usr/lib/gcc/"\n'
  'env["LIBRARY_PATH"]=root+"/usr/lib/gcc/x86_64-linux-gnu/9:"+root+"/usr/lib/x86_64-linux-gnu:"+root+"/lib/x86_64-linux-gnu"\n'
  'env["LD_LIBRARY_PATH"]=root+"/usr/lib/x86_64-linux-gnu:"+env.get("LD_LIBRARY_PATH","")\n'
  'sys.exit(subprocess.call(['+repr(str(driver))+',"--sysroot="+root,*sys.argv[1:]],env=env))\n')
 wrapper.chmod(0o755)
for name,compiler,text,flags,function in [
 ('c','gcc','#include <stddef.h>\nint add(int a,int b){return a+b;}\n',[],'add'),
 ('cpp','g++','#include <vector>\nextern "C" int total(){std::vector<int> a{2,3};return a[0]+a[1];}\n',['-std=c++17'],'total')]:
 p=D/('smoke.'+name);p.write_text(text);out=D/('smoke-'+name+'.so')
 cmd=[str(wrappers/compiler),'-shared','-fPIC',*flags,str(p),'-o',str(out)]
 result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=90)
 (D/('smoke-'+name+'.log')).write_text(result.stdout)
 if result.returncode:raise RuntimeError(result.stdout[-3000:])
 lib=ctypes.CDLL(str(out));assert (lib.add(2,3) if function=='add' else lib.total())==5
v=dict(schema='qawm-private-mirrored-toolchain-v75',epoch=time.time(),root=str(root),CC=str(wrappers/'gcc'),CXX=str(wrappers/'g++'),
 source_archive_sha256=source['archive']['sha256'],source_packages=source['packages'],all_mirrored_file_hashes_match=True,
 C_shared_library_smoke=True,CPP17_shared_library_smoke=True,system_packages_installed=False,existing_runtime_libraries_changed=False,CUDA_not_started=True)
(D/'READY.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''

if __name__=='__main__':
 n=connection('219.223.181.7',25118);a=connection('10.103.9.37',50791);sn=n.open_sftp();sa=a.open_sftp()
 try:
  native=json.loads(execute(n,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(PREPARE.replace('DIR',repr(N))),180))
  mkdir(sa,A)
  digest=copy(sn,sa,N+'/toolchain.tar.gz',A+'/toolchain.tar.gz');assert digest==native['archive']['sha256']
  copy(sn,sa,N+'/READY.json',A+'/SOURCE_READY.json')
  result=json.loads(execute(a,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(RESTORE.replace('DIR',repr(A))),180))
 finally:sn.close();sa.close();n.close();a.close()
 (HERE/'PRIVATE_COMPILER_READY_V75.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
