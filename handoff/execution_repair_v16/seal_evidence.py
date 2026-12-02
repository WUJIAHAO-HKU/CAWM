"""Hash completed native records; active and cancelled directories stay identified."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,importlib.metadata,subprocess
D=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()
records=[];directories=[]
for folder in D.iterdir():
    if not folder.is_dir() or folder.name.startswith('__'):continue
    eligible=(folder/'result.json').exists() or folder.name=='allocator_training' and (D/'utility.pt').exists()
    directories.append(dict(path=folder.name,sealed=eligible))
    if not eligible:continue
    for path in folder.rglob('*'):
        if path.is_file() and path.suffix not in ('.log','.pyc') and '__pycache__' not in path.parts:
            records.append(dict(path=str(path.relative_to(D)),bytes=path.stat().st_size,sha256=sha(path)))
for path in D.iterdir():
    if path.is_file() and (path.suffix=='.py' or path.name in ('utility.pt','utility.json','UTILITY_SOURCES.json','PILOT_MANIFEST.json','UTILITY_MANIFEST.json','TASK1_CANONICAL.json','ALLOCATOR_RESUME.json')):
        records.append(dict(path=path.name,bytes=path.stat().st_size,sha256=sha(path)))
environment=dict(python=platform.python_version(),platform=platform.platform(),packages={})
for name in ('torch','numpy','isaacsim'):
    try:environment['packages'][name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:pass
environment['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
report=dict(schema='qawm-native-evidence-inventory-v16',created_at=datetime.now(timezone.utc).isoformat(),files=records,directories=directories,environment=environment,
  scope='Integrity inventory only; execution success is determined by CHAIN_AUDIT.json')
(D/'EVIDENCE_INVENTORY.json').write_text(json.dumps(report,indent=2));print('Sealed files:',len(records))
