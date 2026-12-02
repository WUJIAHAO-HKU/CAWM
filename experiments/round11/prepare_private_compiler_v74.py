"""Prepare an isolated compiler for physical-kernel fusion; install no system packages."""
from pathlib import Path
import ctypes,hashlib,json,os,re,shutil,subprocess,time,traceback

D=Path(__file__).resolve().parent
status=dict(pid=os.getpid(),system_packages_installed=False,running_training_environment_changed=False,
 actual_optimizer_updates=0,formal_SR=None,engineering_only=True)
def save(**v):
 status.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(status,indent=2)+'\n');p.replace(D/'STATUS.json')
def command(args,timeout=240,**kwargs):
 p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout,**kwargs)
 with (D/'commands.log').open('a') as f:f.write(json.dumps(args)+'\n'+p.stdout+'\n')
 if p.returncode:raise RuntimeError('Private compiler preparation failed: '+str(args)+'\n'+p.stdout[-2500:])
 return p.stdout
def main():
 try:
  save(phase='refresh_apt_metadata_only')
  command(['apt-get','-o','Acquire::Retries=1','-o','Acquire::http::Timeout=20','update'],timeout=240)
  save(phase='simulate_dependency_download_no_install')
  simulation=command(['apt-get','--simulate','--no-install-recommends','--no-remove','install','gcc','g++'],timeout=60)
  (D/'SIMULATION.txt').write_text(simulation)
  debs=D/'debs';(debs/'partial').mkdir(parents=True,exist_ok=True)
  save(phase='download_toolchain_packages_only')
  command(['apt-get','-y','--download-only','--no-install-recommends','--no-remove',
   '-o','Dir::Cache::archives='+str(debs),'-o','Acquire::Retries=1','-o','Acquire::http::Timeout=20',
   'install','gcc','g++'],timeout=300)
  root=D/'root';root.mkdir(exist_ok=False)
  packages={}
  for p in sorted(debs.glob('*.deb')):
   packages[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
   command(['dpkg-deb','--extract',str(p),str(root)],timeout=60)
  save(phase='compile_private_C_and_CPP_smokes',downloaded_deb_count=len(packages))
  wrappers=D/'bin';wrappers.mkdir(exist_ok=True)
  candidates=sorted((root/'usr/bin').glob('x86_64-linux-gnu-gcc-[0-9]*'))
  gcc=candidates[-1];version=gcc.name.rsplit('-',1)[1];gxx=root/'usr/bin'/('x86_64-linux-gnu-g++-'+version)
  for name,program in [('gcc',gcc),('g++',gxx)]:
   wrapper=wrappers/name
   wrapper.write_text('#!/usr/bin/python3\nimport os,subprocess,sys\nroot='+repr(str(root))+'\n'
    'env=dict(os.environ)\nenv["PATH"]=root+"/usr/bin:"+env.get("PATH","")\n'
    'env["GCC_EXEC_PREFIX"]=root+"/usr/lib/gcc/"\n'
    'env["LIBRARY_PATH"]=root+"/usr/lib/gcc/x86_64-linux-gnu/'+version+':"+root+"/usr/lib/x86_64-linux-gnu:"+root+"/lib/x86_64-linux-gnu"\n'
    'env["LD_LIBRARY_PATH"]=root+"/usr/lib/x86_64-linux-gnu:"+env.get("LD_LIBRARY_PATH","")\n'
    'sys.exit(subprocess.call(['+repr(str(program))+',"--sysroot="+root,*sys.argv[1:]],env=env))\n')
   wrapper.chmod(0o755)
  c=D/'smoke.c';c.write_text('#include <stddef.h>\nint add(int a,int b){return a+b;}\n')
  command([str(wrappers/'gcc'),'-shared','-fPIC',str(c),'-o',str(D/'smoke-c.so')],timeout=60)
  lib=ctypes.CDLL(str(D/'smoke-c.so'));assert lib.add(2,3)==5
  cpp=D/'smoke.cpp';cpp.write_text('#include <vector>\nextern "C" int total(){std::vector<int> a{2,3};return a[0]+a[1];}\n')
  command([str(wrappers/'g++'),'-shared','-fPIC','-std=c++17',str(cpp),'-o',str(D/'smoke-cpp.so')],timeout=60)
  lib=ctypes.CDLL(str(D/'smoke-cpp.so'));assert lib.total()==5
  receipt=dict(schema='qawm-private-toolchain-v74',epoch=time.time(),root=str(root),CC=str(wrappers/'gcc'),CXX=str(wrappers/'g++'),
   package_sha256=packages,system_packages_installed=False,existing_runtime_libraries_changed=False,
   C_shared_library_smoke=True,CPP17_shared_library_smoke=True,CUDA_not_started=True)
  (D/'READY.json').write_text(json.dumps(receipt,indent=2)+'\n')
  save(phase='private_compiler_ready',receipt=receipt)
 except BaseException as e:
  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
