from pathlib import Path
import sys,paramiko,shlex
here=Path(__file__).resolve().parent
root='/root/blockdata/qawm-video-v219-local-vdw-compliant'
client=paramiko.SSHClient();client.load_system_host_keys()
client.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
def run(cmd):
    _,out,err=client.exec_command(cmd);print(out.read().decode(),end='');print(err.read().decode(),end='');return out.channel.recv_exit_status()
if sys.argv[1]=='start':
    assert run('mkdir -p '+root)==0
    s=client.open_sftp()
    for f in ['jaw_motion.dat','contact.cpp','inputs.json']:s.put(str(here/f),root+'/'+f)
    assert run(f'cd {root} && g++ -std=c++17 -O3 -Wall contact.cpp -o solve')==0
    for sub,a,d0,arm in [(800,60,1,'cut'),(1600,60,1,'cut'),(3200,60,1,'cut'),(1600,60,1,'direct'),(1600,30,1,'cut'),(1600,120,1,'cut'),(1600,60,0.7,'cut'),(1600,60,1.5,'cut'),(1600,0,1,'cut')]:
        tag=f'{arm}-{sub}-{a}-{d0}'
        action=f'cd {root} && ./solve jaw_motion.dat {tag}.part {sub} {a} {d0} {arm} && mv {tag}.part {tag}.csv'
        assert run(f'nohup sh -c {shlex.quote(action)} >{root}/{tag}.log 2>&1 </dev/null &')==0
elif sys.argv[1]=='floor':
    s=client.open_sftp();s.put(str(here/'contact.cpp'),root+'/floor.cpp')
    assert run(f'cd {root} && g++ -std=c++17 -O3 floor.cpp -o floor')==0
    for sub,a,arm in [(1600,60,'floorcut'),(1600,60,'floorlift'),(1600,60,'floa'),(3200,60,'floorcut'),(1600,30,'floorcut'),(1600,120,'floorcut')]:
        tag=f'{arm}-{sub}-{a}-1'
        action=f'cd {root} && ./floor jaw_motion.dat {tag}.part {sub} {a} 1 {arm} && mv {tag}.part {tag}.csv'
        assert run(f'nohup sh -c {shlex.quote(action)} >{root}/{tag}.log 2>&1 </dev/null &')==0
elif sys.argv[1]=='placed':
    s=client.open_sftp();s.put(str(here/'contact.cpp'),root+'/placed.cpp')
    assert run(f'cd {root} && g++ -std=c++17 -O3 placed.cpp -o placed')==0
    for sub,a,arm in [(1600,60,'placedcut'),(3200,60,'placedcut'),(800,60,'placedcut'),(1600,60,'placedlift'),(1600,60,'placedhorizontal'),(1600,30,'placedcut'),(1600,120,'placedcut')]:
        tag=f'{arm}-{sub}-{a}-1'
        action=f'cd {root} && ./placed jaw_motion.dat {tag}.part {sub} {a} 1 {arm} && mv {tag}.part {tag}.csv'
        assert run(f'nohup sh -c {shlex.quote(action)} >{root}/{tag}.log 2>&1 </dev/null &')==0
elif sys.argv[1]=='matched':
    s=client.open_sftp();s.put(str(here/'contact.cpp'),root+'/matched.cpp')
    assert run(f'cd {root} && g++ -std=c++17 -O3 matched.cpp -o matched')==0
    for arm in ['matchedslide','matchedlift']:
        action=f'cd {root} && ./matched jaw_motion.dat {arm}.part 3200 60 1 {arm} && mv {arm}.part {arm}.csv'
        assert run(f'nohup sh -c {shlex.quote(action)} >{root}/{arm}.log 2>&1 </dev/null &')==0
elif sys.argv[1]=='witness':
    s=client.open_sftp();s.put(str(here/'contact.cpp'),root+'/witness.cpp')
    assert run(f'cd {root} && g++ -std=c++17 -O3 witness.cpp -o witness')==0
    for sub in [1600,3200]:
        tag=f'witness-{sub}'
        action=f'cd {root} && ./witness jaw_motion.dat {tag}.part {sub} 60 1 placedcut && mv {tag}.part {tag}.csv'
        assert run(f'nohup sh -c {shlex.quote(action)} >{root}/{tag}.log 2>&1 </dev/null &')==0
elif sys.argv[1]=='summary':
    s=client.open_sftp();s.put(str(here/'measure.py'),root+'/measure.py')
    assert run(f'cd {root} && /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python measure.py .')==0
    s.get(root+'/summary.json',str(here/'summary.json'))
elif sys.argv[1]=='get':
    s=client.open_sftp()
    for f in sys.argv[2:]:s.get(root+'/'+f,str(here/f))
else:run('cd '+root+' && '+sys.argv[2])
client.close()
