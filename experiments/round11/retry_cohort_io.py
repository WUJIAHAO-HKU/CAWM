"""Retry transient shared-storage rename failures, without changing physics/data."""
import errno
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time

ORIGINAL_REPLACE = os.replace
ROOT = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
ALLOWED = tuple(str(ROOT/name)+'/' for name in
                ['contact-motion-excitation-train-v1', 'contact-wide-aperture-train-v1'])
LOG = Path('/tmp/qawm-contact-cohort-rename-retries-v1.jsonl')


def note(value):
    value.update(epoch=time.time(), pid=os.getpid())
    with LOG.open('a') as stream:
        stream.write(json.dumps(value)+'\n')


def replace(source, destination, *args, **kwargs):
    if args or kwargs or not str(Path(destination).absolute()).startswith(ALLOWED):
        return ORIGINAL_REPLACE(source, destination, *args, **kwargs)
    deadline = time.monotonic()+30
    retries = 0
    source_path = Path(source)
    expected_digest = None
    if source_path.is_file():
        digest = hashlib.sha256()
        with source_path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        expected_digest = digest.hexdigest()
    while True:
        try:
            result = ORIGINAL_REPLACE(source, destination)
            if retries:
                note(dict(phase='rename_recovered', source=str(source), destination=str(destination), retries=retries))
            return result
        except OSError as error:
            if error.errno not in (errno.EIO, errno.EBUSY, errno.ESTALE, errno.ETIMEDOUT):
                raise
            if not Path(source).exists():
                # Some network filesystems report EIO after the rename has
                # completed. Accept only a byte-verified destination, using the
                # digest retained before issuing the actual rename.
                if expected_digest is not None and Path(destination).is_file():
                    digest = hashlib.sha256()
                    with Path(destination).open('rb') as stream:
                        for block in iter(lambda: stream.read(1024*1024), b''):
                            digest.update(block)
                    if digest.hexdigest() == expected_digest:
                        note(dict(phase='ambiguous_remote_rename_verified_complete',
                                  source=str(source),destination=str(destination),
                                  sha256=expected_digest,error=repr(error)))
                        return None
                raise
            retries += 1
            note(dict(phase='transient_rename_retry', source=str(source), destination=str(destination),
                      retries=retries, error=repr(error)))
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(.2*retries, 2))


def install():
    os.replace = replace
    # Python 3.8 pathlib caches os.replace in its accessor at import time.
    # Route Path.replace explicitly as well, retaining the original return type.
    def path_replace(self, target):
        replace(self, target)
        return type(self)(target)
    Path.replace = path_replace


if __name__ == '__main__':
    entry = Path(sys.argv[1]).resolve()
    if not str(entry).startswith(ALLOWED):
        raise ValueError('I/O wrapper entry escaped the two declared TRAIN cohorts')
    install()
    sys.path.insert(0, str(entry.parent))
    sys.argv = sys.argv[1:]
    runpy.run_path(str(entry), run_name='__main__')
