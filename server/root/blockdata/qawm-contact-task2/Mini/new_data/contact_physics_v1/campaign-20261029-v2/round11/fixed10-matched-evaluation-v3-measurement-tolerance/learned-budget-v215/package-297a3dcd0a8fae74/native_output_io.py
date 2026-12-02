"""Bounded native-output rename recovery, accepting only verified exact bytes."""
import errno
import hashlib
import json
import os
from pathlib import Path
import time

_ORIGINAL_REPLACE=os.replace
_SCOPES=[]


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def _note(value):
    value.update(pid=os.getpid(),epoch=time.time())
    with Path('/tmp/qawm-native-output-rename-recovery-v204.jsonl').open('a') as stream:
        stream.write(json.dumps(value)+'\n')


def replace(source,destination,*args,**kwargs):
    if args or kwargs or not str(Path(destination).absolute()).startswith(tuple(_SCOPES)):
        return _ORIGINAL_REPLACE(source,destination,*args,**kwargs)
    before=digest(source) if Path(source).is_file() else None
    deadline=time.monotonic()+30;retries=0
    while True:
        try:return _ORIGINAL_REPLACE(source,destination)
        except OSError as error:
            if error.errno not in [errno.EIO,errno.EBUSY,errno.ESTALE,errno.ETIMEDOUT]:raise
            try:
                source_exists=Path(source).exists()
                if not source_exists:
                    if before is not None and Path(destination).is_file() and digest(destination)==before:
                        _note(dict(phase='ambiguous_rename_verified_complete',source=str(source),destination=str(destination),sha256=before))
                        return None
                    raise
            except OSError as verification_error:
                # A network filesystem can fail the verification stat/read
                # after a failed rename. Keep both errors inside the same
                # bounded retry; never infer completion from missing metadata.
                if verification_error.errno not in [errno.EIO,errno.EBUSY,errno.ESTALE,errno.ETIMEDOUT]:raise
                error=verification_error
            retries+=1
            if time.monotonic()>=deadline:raise
            _note(dict(phase='bounded_rename_retry',source=str(source),destination=str(destination),retry=retries,error=repr(error)))
            time.sleep(min(.2*retries,2.))


def install(output_root):
    root=Path(output_root).resolve()
    if root==root.parent:raise ValueError('A declared experiment output directory is required')
    scope=str(root)+'/'
    if scope not in _SCOPES:_SCOPES.append(scope)
    os.replace=replace
    def path_replace(self,target):
        replace(self,target)
        return type(self)(target)
    Path.replace=path_replace
    return dict(scope=str(root),bounded_retry_seconds=30,completed_rename_requires_source_SHA_match=True,
        physics_actions_observations_and_metrics_modified=False)
