"""Lossless SQLite transport; compressed files load directly into memory."""
from pathlib import Path
import sqlite3,gzip,hashlib,json
def open_database(root):
    root=Path(root);raw=root/'SYNTHETIC_episodes.sqlite';compressed=root/'SYNTHETIC_episodes.sqlite.gz'
    if raw.exists():return sqlite3.connect('file:'+str(raw)+'?mode=ro',uri=True)
    payload=gzip.decompress(compressed.read_bytes())
    record=json.loads((root/'DATABASE_STORAGE.json').read_text())
    assert hashlib.sha256(payload).hexdigest()==record['sqlite_sha256']
    db=sqlite3.connect(':memory:');db.deserialize(payload);db.execute('PRAGMA query_only=ON');return db
def compress_database(root):
    root=Path(root);raw=root/'SYNTHETIC_episodes.sqlite';payload=raw.read_bytes()
    blob=gzip.compress(payload,compresslevel=6,mtime=0)
    target=root/'SYNTHETIC_episodes.sqlite.gz';target.write_bytes(blob)
    assert gzip.decompress(target.read_bytes())==payload
    (root/'DATABASE_STORAGE.json').write_text(json.dumps(dict(compression='gzip lossless; deserialize SQLite in RAM',
      sqlite_bytes=len(payload),compressed_bytes=len(blob),sqlite_sha256=hashlib.sha256(payload).hexdigest(),
      compressed_sha256=hashlib.sha256(blob).hexdigest()),indent=2),encoding='utf-8')
    raw.unlink();return len(payload),len(blob)
if __name__=='__main__':print(compress_database(Path(__file__).resolve().parent))
