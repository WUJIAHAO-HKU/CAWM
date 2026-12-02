"""Regression for the observed rename-EIO followed by stat-EIO failure."""
from pathlib import Path
import errno,json,os,tempfile
from unittest.mock import patch
import native_output_io_v204 as io

def main():
 results=[]
 with tempfile.TemporaryDirectory() as root:
  root=Path(root);io._SCOPES.append(str(root)+os.sep);io._note=lambda x:None
  real_replace=io._ORIGINAL_REPLACE;real_exists=Path.exists
  for ambiguous in [False,True]:
   source=root/('source-'+str(ambiguous));target=root/('target-'+str(ambiguous));source.write_bytes(b'exact scientific result\n')
   counts=dict(replace=0,stat=0)
   def replace(a,b):
    counts['replace']+=1
    if counts['replace']==1:
     if ambiguous:real_replace(a,b)
     raise OSError(errno.EIO,'injected network rename error')
    return real_replace(a,b)
   def exists(path):
    if path==source and counts['stat']==0:
     counts['stat']+=1;raise OSError(errno.EIO,'injected metadata error')
    return real_exists(path)
   with patch.object(io,'_ORIGINAL_REPLACE',replace),patch.object(Path,'exists',exists),patch.object(io.time,'sleep',lambda _:None):
    # An ambiguous successful rename needs a second failed rename before the
    # same exact target can be verified. Missing source is transient metadata,
    # never permission to overwrite a different result.
    if ambiguous:
     def ambiguous_replace(a,b):
      counts['replace']+=1
      if counts['replace']==1:real_replace(a,b)
      raise OSError(errno.EIO,'ambiguous committed rename')
     with patch.object(io,'_ORIGINAL_REPLACE',ambiguous_replace):io.replace(source,target)
    else:io.replace(source,target)
   assert target.read_bytes()==b'exact scientific result\n' and not source.exists()
   results.append(dict(ambiguous=ambiguous,passed=True,**counts))
 print(json.dumps(results))

if __name__=='__main__':main()
