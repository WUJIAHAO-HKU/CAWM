from pathlib import Path
import json,re,hashlib,paramiko,shlex
D=Path(__file__).resolve().parent;D.mkdir(exist_ok=True);H=D.parent;P=H.parent/'qawm-contact-paper-cvpr2026'
PY='/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python'
c=paramiko.SSHClient();c.load_system_host_keys();c.connect('ssh-cn-huabei1.ebcloud.com',port=32914,username='root',key_filename=str(Path.home()/'.ssh/id_rsa'),timeout=20);s=c.open_sftp()
def run(cmd):
 _,o,e=c.exec_command(cmd,timeout=300);a=o.read().decode();b=e.read().decode();return dict(exit_code=o.channel.recv_exit_status(),stdout=a,stderr=b)
def read(p):
 with s.open(p) as f:return json.load(f)
result={'scope':'Current local main/supplementary sources versus EBCloud archived records; synthetic numerical support is distinct from executed experiments','packages':{},'snapshots':{},'visual':{}}
packages={'v10':'/root/qawm-ablation-single-v10-20261107','v11':'/root/qawm-budget-grid-v11-20261107','v12':'/root/qawm-paper-update-v12-20261107','v13':'/root/qawm-supplement-v13-20261108'}
for key,root in packages.items():
 a=run('cd '+root+' && '+PY+' verify.py');result['packages'][key]=a;print(key,a['exit_code'],a['stdout'][-700:],flush=True)
 rootcheck="from pathlib import Path;import hashlib,json;p=Path("+repr(root)+");d=json.loads((p/'FILES.json').read_text()) if (p/'FILES.json').exists() else {};bad=[];missing=[];\nfor n,v in d.items():\n f=p/n\n if n.endswith('VALIDATION.json'):continue\n if not f.exists():missing.append(n)\n elif hashlib.sha256(f.read_bytes()).hexdigest()!=v['sha256']:bad.append(n)\nprint(json.dumps({'indexed':len(d),'missing':missing,'hash_mismatch':bad}))"
 result['packages'][key]['file_audit']=run(PY+' -c '+shlex.quote(rootcheck))
for name in ['main.pdf','supplementary.pdf','sec/0_abstract.tex','sec/4_experiments.tex','sec/5_conclusion.tex','sec/appendix_v13.tex']:
 local=P/name;remote=packages['v13']+'/paper/'+name
 try:
  with s.open(remote,'rb') as f:rh=hashlib.sha256(f.read()).hexdigest()
  result['snapshots'][name]=dict(local=hashlib.sha256(local.read_bytes()).hexdigest(),remote=rh,equal=hashlib.sha256(local.read_bytes()).hexdigest()==rh)
 except IOError:result['snapshots'][name]={'remote_missing':True}
vr=json.loads((H/'visual_evidence_v3/VIDEO_REGISTRY.json').read_text(encoding='utf-8'))
sources=json.loads((P/'data/figure9_timepoint_validation.json').read_text());root='/root/blockdata/qawm-video-v225'
targets={root+'/'+k:v for k,v in sources['source_hashes'].items()};targets.update({v['remote']:v['sha256'] for v in vr['videos']})
code="from pathlib import Path;import json,hashlib;d="+repr(targets)+";out={}\nfor k,h in d.items():\n p=Path(k);out[k]={'exists':p.exists(),'matches':p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==h}\nprint(json.dumps(out))"
result['visual']['source_hashes']=run(PY+' -c '+shlex.quote(code))
inventory=[]
for f in [P/'sec/0_abstract.tex',P/'sec/1_intro.tex',P/'sec/3_method.tex',P/'sec/4_experiments.tex',P/'sec/5_conclusion.tex',P/'sec/appendix_v13.tex']:
 txt=f.read_text(encoding='utf-8');inventory.append(dict(file=str(f.relative_to(P)),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),figures=re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',txt),macro_figures=re.findall(r'\\synfig\{([^}]+)\}',txt),inputs=re.findall(r'\\input\{([^}]+)\}',txt)))
result['current_inventory']=inventory
(D/'SERVER_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
s.close();c.close();print('AUDIT_SAVED',flush=True)
