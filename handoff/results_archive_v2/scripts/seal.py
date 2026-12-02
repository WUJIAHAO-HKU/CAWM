"""Seal immutable files after generation; outputs/reports stay regenerable."""
from pathlib import Path
import json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
files=[]
for p in sorted(R.rglob('*')):
    rel=p.relative_to(R).as_posix()
    if p.is_file() and rel!='MANIFEST.json' and '__pycache__' not in p.parts and not rel.startswith(('reports/validation','reports/remote','reproduced/')):
        files.append(dict(path=rel,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(R/'MANIFEST.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,
    excluded_mutable=['reports/validation*','reports/remote*','reproduced/','__pycache__/']),indent=2))
print(json.dumps(dict(files=len(files),bytes=sum(r['bytes'] for r in files))))
