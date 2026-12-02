import sys,shlex,paramiko
from pathlib import Path
D=Path(__file__).resolve().parent;R='/root/blockdata/qawm-video-v224';base='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1'
python='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
def run(cmd):
    _,out,err=c.exec_command(cmd,timeout=55);print(out.read().decode(errors='replace'),err.read().decode(errors='replace'));assert out.channel.recv_exit_status()==0
s=c.open_sftp()
if sys.argv[1]=='upload':
    run('mkdir -p '+R)
    for f in sys.argv[2:]:s.put(str(D/f),R+'/'+f)
elif sys.argv[1]=='get':
    for f in sys.argv[2:]:
        target=D/f;target.parent.mkdir(parents=True,exist_ok=True);s.get(R+'/'+f,str(target),max_concurrent_prefetch_requests=32)
elif sys.argv[1]=='start':
    name=sys.argv[2]
    run(f'cd {R} && g++ -O3 -std=c++17 -shared -fPIC backend.cpp -o backend.so')
    cmd=f'cd {R} && export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && exec {python} -u capture.py --root {base} --output {R}/{name}'
    run(f'nohup bash -c {shlex.quote(cmd)} >{R}/{name}.log 2>&1 </dev/null & echo $!')
else:run(f'cd {R} && '+sys.argv[2])
c.close()

