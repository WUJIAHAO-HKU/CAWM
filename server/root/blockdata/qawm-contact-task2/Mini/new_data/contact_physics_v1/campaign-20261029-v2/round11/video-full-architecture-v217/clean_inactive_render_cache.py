"""Remove only this demo's temporary renderer caches for exited workers."""
from pathlib import Path
import re,shutil,json
root=Path('/root/blockdata/qawm-video-v217/runtime').resolve()
assert str(root)=='/root/blockdata/qawm-video-v217/runtime'
removed=[]
for item in root.iterdir():
    match=re.fullmatch(r'(\d+)-[A-Za-z0-9_-]+',item.name)
    if not match or item.is_symlink() or not item.is_dir():continue
    if Path('/proc',match[1]).exists():continue
    resolved=item.resolve();assert resolved.parent==root
    size=sum(p.stat().st_size for p in item.rglob('*') if p.is_file() and not p.is_symlink())
    shutil.rmtree(resolved)
    removed.append(dict(directory=item.name,bytes=size))
print(json.dumps(dict(removed=removed,freed_bytes=sum(x['bytes'] for x in removed))))
