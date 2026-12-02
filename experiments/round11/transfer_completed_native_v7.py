"""Wait for the complete teacher, then bind the verified exact native executor."""
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
base = HERE/'transfer_completed_native_v6.py'
text = base.read_text()
text = text.replace('V6', 'V7').replace('-v6', '-v7').replace('_v6', '_v7')
anchor = "helpers={'bind_completed_native_v7.py':'bind_completed_native_v7.py',"
assert text.count(anchor) == 1
text = text.replace(anchor, anchor+"\n                    'bind_completed_native_v6.py':'bind_completed_native_v6.py',\n                    'NATIVE_EXACT_EXECUTOR_ADMISSION.json':'NATIVE_EXACT_EXECUTOR_ADMISSION.json',", 1)
text = text.replace("watcher_source_sha256=SOURCE_SHA)",
    "watcher_source_sha256=SOURCE_SHA,base_watcher_sha256="+repr(hashlib.sha256(base.read_bytes()).hexdigest())+")", 1)
compile(text, '<completed-teacher-exact-executor-transfer>', 'exec')
exec(compile(text, '<completed-teacher-exact-executor-transfer>', 'exec'))
