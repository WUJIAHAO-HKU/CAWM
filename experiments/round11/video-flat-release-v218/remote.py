from pathlib import Path
import paramiko,sys
D=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-flat-release-v218'
c=paramiko.SSHClient();c.load_system_host_keys()
c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=15)
s=c.open_sftp()
if sys.argv[1]=='upload':
    try:s.mkdir(R)
    except OSError:pass
    for name in sys.argv[2:]:s.put(str(D/name),R+'/'+name)
elif sys.argv[1]=='get':
    for name in sys.argv[2:]:
        dst=D/name;dst.parent.mkdir(parents=True,exist_ok=True);s.get(R+'/'+name,str(dst))
else:
    _,o,e=c.exec_command(sys.argv[2],timeout=50)
    print(o.read().decode(errors='replace'));print(e.read().decode(errors='replace'))
c.close()
