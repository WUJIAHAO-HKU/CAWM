"""Run the existing detached CPU telemetry without dying on transient NFS IO."""
from pathlib import Path
import errno
import json
import os
import time
import traceback
from watch_transport_v147 import cycle

F = Path(__file__).resolve().parent
TRANSIENT = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EBUSY}
JOURNAL = Path('/tmp/qawm-public-telemetry-v149-%s.jsonl' % os.getpid())

if __name__ == '__main__':
    deadline = time.time() + 7 * 86400
    while time.time() < deadline:
        try:
            output = cycle()
            output['supervisor_version'] = 149
            temporary = F / 'LIVE_TRANSPORT.pending'
            temporary.write_text(json.dumps(output, indent=2))
            temporary.replace(F / 'LIVE_TRANSPORT.json')
        except Exception as error:
            output = dict(pid=os.getpid(), epoch=time.time(), error=repr(error),
                          traceback=traceback.format_exc(), policy_modified=False,
                          phase='transient_storage_retry' if isinstance(error, OSError)
                          and error.errno in TRANSIENT else 'audit_requires_repair')
            with JOURNAL.open('a') as stream:
                stream.write(json.dumps(output) + '\n')
            if output['phase'] == 'audit_requires_repair':
                raise
        time.sleep(30)
