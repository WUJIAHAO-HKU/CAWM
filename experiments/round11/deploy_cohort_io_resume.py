"""Deploy I/O-only recovery; current SDK worker is left to finish."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection, mkdir
from transfer_completed_native import execute

HERE = Path(__file__).resolve().parent
R = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
DEST = R+'/operations/cohort-io-resume-v1'


def main():
    c = connection('219.223.181.7', 25118)
    s = c.open_sftp()
    try:
        mkdir(s, DEST)
        files = {}
        for name in ['retry_cohort_io.py', 'resume_fixed_rgb_cohorts.py']:
            raw = (HERE/name).read_bytes()
            compile(raw, name, 'exec')
            with s.open(DEST+'/'+name, 'wb') as stream:
                stream.write(raw)
            files[name] = hashlib.sha256(raw).hexdigest()
        for cohort in ['contact-motion-excitation-train-v1', 'contact-wide-aperture-train-v1']:
            raw = s.open(R+'/'+cohort+'/run-one.sh').read().decode()
            original = ' -u "'+R+'/'+cohort+'/training_runner.py"'
            replacement = ' -u "'+DEST+'/retry_cohort_io.py" "'+R+'/'+cohort+'/training_runner.py"'
            if raw.count(original) != 1:
                raise RuntimeError('Unexpected frozen collector launcher')
            raw = raw.replace(original, replacement).encode()
            name = cohort+'-run-one.sh'
            with s.open(DEST+'/'+name, 'wb') as stream:
                stream.write(raw)
            files[name] = hashlib.sha256(raw).hexdigest()
        code = '''from pathlib import Path
import json,subprocess,time
D=Path(%r)
for pid in [17756,62788]:
 p=Path('/proc',str(pid),'cmdline')
 if p.exists():raise RuntimeError('Original coordinator still alive; do not duplicate owners')
child=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'resume_fixed_rgb_cohorts.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:raise RuntimeError('I/O recovery owner exited')
record=dict(phase='live',pid=child.pid,files=%r,shared_filesystem_transient_rename_retries_only=True,current_SDK_worker_interrupted=False,epoch=time.time())
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
''' % (DEST, files)
        result = json.loads(execute(c, 'python3 -c '+shlex.quote(code)))
        (HERE/'COHORT_IO_RECOVERY_DEPLOY.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result))
    finally:
        s.close()
        c.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
