"""Idempotent exact JSON commits; telemetry I/O never terminates native physics."""
from pathlib import Path
import errno,hashlib,json,os,tempfile,time,uuid
_replace=os.replace
_transient={errno.ENOENT,errno.EIO,errno.EBUSY,errno.ESTALE,errno.ETIMEDOUT,errno.EAGAIN}
def mirror_path(path):
 digest=hashlib.sha256(str(Path(path).absolute()).encode()).hexdigest()
 return Path(tempfile.gettempdir())/'qawm-evaluation-telemetry-v2'/(digest+'.json')
def _local_mirror(path,payload):
 target=mirror_path(path);target.parent.mkdir(parents=True,exist_ok=True)
 temporary=target.with_name(target.name+'.'+uuid.uuid4().hex+'.pending')
 try:temporary.write_bytes(payload);_replace(temporary,target)
 finally:
  try:temporary.unlink(missing_ok=True)
  except OSError:pass
def write_json(path,value,*,essential=True,retry_seconds=None):
 path=Path(path);payload=(json.dumps(value,indent=2)+'\n').encode()
 if not essential:
  try:_local_mirror(path,payload)
  except OSError:pass
 deadline=time.monotonic()+(30 if essential else .5) if retry_seconds is None else time.monotonic()+retry_seconds
 while True:
  pending=path.with_name(path.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.pending')
  try:
   pending.write_bytes(payload);_replace(pending,path);return True
  except OSError as error:
   try:
    if path.read_bytes()==payload:return True
   except OSError:pass
   if essential and error.errno not in _transient:raise
   if time.monotonic()>=deadline:
    if essential:raise
    return False
   time.sleep(.03)
  finally:
   try:pending.unlink(missing_ok=True)
   except OSError:pass
def read_json(path,*,required=True,default=None):
 values=[];last=None
 for candidate in [Path(path),mirror_path(path)]:
  try:values.append(json.loads(candidate.read_text()))
  except (OSError,ValueError) as error:last=error
 if values:
  return max(values,key=lambda v:float(v.get('epoch',v.get('updated_epoch',0))) if isinstance(v,dict) else 0)
 if required:raise last
 return default
