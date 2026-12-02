"""Mirror only frozen public training files and four quiescent real seeds.

No native GPU job is launched. The exact absolute source/data paths are kept
so that the unchanged trainer's strict resume contract remains meaningful.
"""
from pathlib import Path
import hashlib,json,shlex,time
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'
SD=B+'/round11/native-CPU-grounding-transfer-v1'
ND='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/native-CPU-grounding-offload-v1'

def main():
 a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118)
 s=a.open_sftp();d=n.open_sftp()
 try:
  code=r'''from pathlib import Path
import hashlib,json,os,signal,tarfile,time
B=Path(%r);T=Path(%r);D=Path(%r);old=B/'round11/additional-seeds-CPU-grounding-v3-quota-aware'
q=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');period=q.with_name('cpu.cfs_period_us');cores=int(q.read_text())/int(period.read_text());assert cores==2
state=json.loads((old/'STATUS.json').read_text());assert not state['children'] and state['phase']=='awaiting_actual_CPU_quota_increase'
pid=state['pid'];args=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0');assert str(old/'quota_aware_CPU_owner.py').encode() in args
if D.exists():raise RuntimeError('Preserve existing native CPU handoff')
D.mkdir();(D/'CPU_OWNER_BEFORE_HANDOFF.json').write_text(json.dumps(state,indent=2))
os.kill(pid,signal.SIGTERM)
deadline=time.time()+20
while Path('/proc',str(pid),'cmdline').exists() and time.time()<deadline:
 if not Path('/proc',str(pid),'cmdline').read_bytes():break
 time.sleep(.2)
files=set()
for root in [T/'source',T/'campaign',T/'data']:
 for p in root.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':files.add(p)
files.add(T/'READY.json')
for variant in ['M0','A2']:
 for seed in [1,2]:
  root=T/'runs'/variant/('seed'+str(seed))/'grounding'
  for name in ['checkpoint.pt','protocol.json','status.json','training.jsonl']:files.add(root/name)
for root in [B/'source-v4-kernel5',B/'round11/integrated-release-v7-margin2']:
 manifest=json.loads((root/'source-manifest.json').read_text());members=manifest.get('files',manifest)
 for name,digest in members.items():
  assert isinstance(digest,str) and len(digest)==64 and not Path(name).is_absolute() and '..' not in Path(name).parts
  p=root/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name;files.add(p)
 files.add(root/'source-manifest.json')
files.add(B/'round6/formal-main-campaign-v1/ablation_variants.py')
rows=[]
for p in sorted(files):
 assert B in p.parents and p.is_file(),str(p)
 rows.append(dict(path=str(p),archive_member=str(p.relative_to(B)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
manifest=dict(schema='native-CPU-training-relocation-v1',source_quiescent_CPU_owner=pid,source_root=str(B),
 files=rows,total_bytes=sum(x['bytes'] for x in rows),private_simulator_diagnostics_included=False,modified_frozen_sources=False,
 original_grounding_recipe_updates=5000,original_effective_batch=16,all_joint_counts_at_relocation=0)
(D/'FILES.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(D/'mirror.tar','w',dereference=True) as archive:
 for row in rows:archive.add(row['path'],arcname=row['archive_member'],recursive=False)
v=dict(archive_path=str(D/'mirror.tar'),archive_bytes=(D/'mirror.tar').stat().st_size,archive_sha256=hashlib.sha256((D/'mirror.tar').read_bytes()).hexdigest(),files_path=str(D/'FILES.json'),file_count=len(rows),source_CPU_quota_cores=cores)
(D/'READY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(B,T,SD)
  result=json.loads(execute(a,'python3 -c '+shlex.quote(code),timeout=90))
  mkdir(d,ND)
  with s.open(result['files_path'],'rb') as f:raw=f.read()
  with d.open(ND+'/FILES.json','wb') as f:f.write(raw)
  digest=hashlib.sha256();sent=0;started=time.time()
  with s.open(result['archive_path'],'rb') as source,d.open(ND+'/mirror.tar.pending','wb') as target:
   target.set_pipelined(True);source.prefetch(result['archive_bytes'])
   while True:
    block=source.read(1024*1024)
    if not block:break
    target.write(block);digest.update(block);sent+=len(block)
  assert sent==result['archive_bytes'] and digest.hexdigest()==result['archive_sha256']
  d.posix_rename(ND+'/mirror.tar.pending',ND+'/mirror.tar')
  code=r'''from pathlib import Path
import hashlib,json,tarfile,time
D=Path(%r);B=Path('/opt/qawm-contact');expected=%r
if B.exists():raise RuntimeError('Do not overwrite a preexisting native training root')
assert hashlib.sha256((D/'mirror.tar').read_bytes()).hexdigest()==expected
manifest=json.loads((D/'FILES.json').read_text());allowed={r['archive_member'] for r in manifest['files']}
with tarfile.open(D/'mirror.tar','r') as archive:
 members=archive.getmembers();assert len(members)==len(allowed)
 for member in members:
  name=Path(member.name);assert member.name in allowed and member.isfile() and not name.is_absolute() and '..' not in name.parts
 B.mkdir()
 for member in members:
  dest=B/member.name;assert B.resolve() in dest.resolve().parents
  dest.parent.mkdir(parents=True,exist_ok=True)
  with archive.extractfile(member) as source,dest.open('wb') as target:
   while True:
    block=source.read(1024*1024)
    if not block:break
    target.write(block)
for row in manifest['files']:
 p=Path(row['path']);assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path']
v=dict(phase='frozen_training_mirror_and_real_seed_checkpoints_verified',file_count=len(allowed),bytes=manifest['total_bytes'],source_paths_unchanged=True,GPU_jobs_started=0,optimizer_updates=0,epoch=time.time())
(D/'MIRROR_READY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(ND,result['archive_sha256'])
  result['native']=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=90));result['transfer_wall_s']=time.time()-started
  (HERE/'NATIVE_CPU_TRAINING_MIRROR_READY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();d.close();a.close();n.close()

if __name__=='__main__':main()
