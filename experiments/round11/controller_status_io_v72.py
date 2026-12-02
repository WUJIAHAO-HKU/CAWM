"""Tolerate transient Windows reader handles in noncritical status replacement."""
from pathlib import Path
import json,os,time

def atomic_json(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.'+str(os.getpid())+'.pending')
 tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 for attempt in range(40):
  try:os.replace(tmp,path);return True
  except PermissionError:time.sleep(min(.02*(attempt+1),.25))
 # An observable failure journal preserves progress and the daemon continues.
 with path.with_suffix('.write-errors.jsonl').open('a',encoding='utf8') as f:
  f.write(json.dumps(dict(epoch=time.time(),pid=os.getpid(),pending=str(tmp),value=value),ensure_ascii=False)+'\n')
 return False
