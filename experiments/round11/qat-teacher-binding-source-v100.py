"""Verify actual float-trainer provenance separately from neural definitions."""
from pathlib import Path
import hashlib,json

def verify_teacher_entry(payload,source_path,expected_digest):
    root=Path(source_path).resolve()
    protocol=payload['training_protocol']
    files=protocol['full_source_files']
    if not files or protocol['full_source_sha256']!=expected_digest:
        raise ValueError('Actual float teacher entry digest differs from its phase binding')
    if set(files)!={p.name for p in root.glob('*.py')}:
        raise ValueError('Actual float entry file set differs from its checkpoint')
    for name,digest in files.items():
        item=(root/name).resolve()
        if Path(name).name!=name or root not in item.parents:
            raise ValueError('Float entry member escapes its declared source root')
        actual=hashlib.sha256(item.read_bytes()).hexdigest()
        if actual!=digest:raise ValueError('Actual float entry source changed:'+name)
    computed=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    if computed!=expected_digest:raise ValueError('Float entry aggregate source digest changed')
    return dict(path=str(root),sha256=computed,files=files,
        scope='Actual checkpoint trainer provenance only; not completed-budget admission')
