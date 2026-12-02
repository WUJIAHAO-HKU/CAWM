"""Bundle native author code and released ACT backbone, excluding old task fits."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--package-root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--openpi-source")
    args=p.parse_args();root=Path(args.package_root).resolve();output=Path(args.output)
    if output.exists():raise ValueError("Source bundle output already exists")
    chosen=[]
    for family in ("act","dp"):
        base=root/family/"source"
        if not base.is_dir():raise FileNotFoundError(base)
        for path in base.rglob("*"):
            if not path.is_file() or path.is_symlink() or any(k in path.parts for k in (".git","__pycache__","node_modules")):continue
            if path.suffix in (".py",".yaml",".yml",".toml") or path.name in ("LICENSE","README.md"):
                chosen.append((path,f"{family}/source/{path.relative_to(base).as_posix()}"))
    cache=root/"act/cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not cache.is_file():raise FileNotFoundError("Released ACT ResNet18 cache must be included explicitly")
    chosen.append((cache,"act/cache/torch/hub/checkpoints/"+cache.name))
    if args.openpi_source:
        base=Path(args.openpi_source).resolve()
        for path in base.rglob("*"):
            if not path.is_file() or path.is_symlink() or any(k in path.relative_to(base).parts for k in (".git",".venv","__pycache__","node_modules")):continue
            if path.suffix in (".py",".yaml",".yml",".toml",".lock") or path.name.startswith("LICENSE"):
                chosen.append((path,"openpi/"+path.relative_to(base).as_posix()))
    rows=[]
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output,"w:gz") as tar:
        for path,name in sorted(chosen,key=lambda item:item[1]):
            payload=path.read_bytes()
            rows.append(dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
            info=tarfile.TarInfo(name);info.size=len(payload);info.mode=0o644;info.mtime=0
            tar.addfile(info,io.BytesIO(payload))
        manifest=json.dumps(dict(schema="qawm-native-baseline-source-bundle-v1",files=rows,
            task1_trained_weights_included=False,datasets_included=False,
            pretrained_backbone="released ImageNet resnet18-f37072fd.pth",
            pi05_released_model_weights_included=False),indent=2).encode()
        info=tarfile.TarInfo("source-manifest.json");info.size=len(manifest);info.mode=0o644;info.mtime=0
        tar.addfile(info,io.BytesIO(manifest))
    print(json.dumps(dict(bundle=str(output.resolve()),files=len(rows),bytes=output.stat().st_size,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":main()
