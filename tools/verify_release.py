"""Verify the published source manifest without third-party dependencies."""
from pathlib import Path
import hashlib
import json
import os

root = Path(__file__).resolve().parents[1]
if os.name == "nt":
    root = Path("\\\\?\\" + str(root))
manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
errors = []
for item in manifest["files"]:
    path = root / item["path"]
    if not path.is_file():
        errors.append(item["path"] + ": missing")
    elif path.stat().st_size != item["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        errors.append(item["path"] + ": changed")
for error in errors:
    print(error)
print(f"Verified {len(manifest['files']) - len(errors)}/{len(manifest['files'])} files")
raise SystemExit(bool(errors))
