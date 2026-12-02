"""Retry exact JSON commits; keep telemetry failures from terminating collection.

Trajectory shards/results remain essential. Status and derived indexes may
fall back to a local mirror, carrying real values without inventing success.
"""
from pathlib import Path
import errno,hashlib,json,os,tempfile,time

_atomic_replace=os.replace
_retryable={errno.EIO,errno.EBUSY,errno.ESTALE,errno.ETIMEDOUT,errno.EAGAIN}

def mirror_path(path):
    identity=hashlib.sha256(str(Path(path).absolute()).encode()).hexdigest()
    return Path(tempfile.gettempdir())/'qawm-collection-io-mirrors-v1'/(identity+'.json')

def write_json(path,value,*,essential=True,retry_seconds=None):
    path=Path(path);payload=(json.dumps(value,indent=2)+'\n').encode()
    deadline=time.monotonic()+(30 if essential else 1) if retry_seconds is None else time.monotonic()+retry_seconds
    pending=path.with_name(path.name+'.'+str(os.getpid())+'.pending')
    count=0
    while True:
        try:
            pending.write_bytes(payload);_atomic_replace(pending,path)
            return True
        except OSError as error:
            if error.errno not in _retryable:raise
            # Network storage can return EIO even after the rename completed.
            try:
                if path.read_bytes()==payload:return True
            except OSError:pass
            count+=1
            if time.monotonic()>=deadline:
                if essential:raise
                mirror=mirror_path(path)
                try:
                    mirror.parent.mkdir(parents=True,exist_ok=True)
                    temp=mirror.with_suffix('.pending');temp.write_bytes(payload);os.rename(temp,mirror)
                except OSError:
                    # The actual in-memory state remains available to the
                    # caller. A failed heartbeat must not stop live physics.
                    pass
                return False
            time.sleep(min(.05*count,.4))

def read_json(path,*,default=None,required=True):
    path=Path(path);last=None
    for attempt in range(4):
        try:return json.loads(path.read_text())
        except FileNotFoundError as error:
            last=error
            if not required:break
        except OSError as error:
            last=error
            if error.errno not in _retryable:raise
        except json.JSONDecodeError as error:last=error
        time.sleep(.05*(attempt+1))
    try:return json.loads(mirror_path(path).read_text())
    except (OSError,ValueError):
        if required:raise last
        return default
