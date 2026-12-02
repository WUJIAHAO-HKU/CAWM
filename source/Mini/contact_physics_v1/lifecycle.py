"""Persist test artifacts before Isaac shutdown can terminate the interpreter."""
import json
from pathlib import Path
import signal
import time

class TestInterrupted(RuntimeError):
    pass

def interruption(signum,frame):
    raise TestInterrupted('Environment test interrupted by signal '+str(signum))

def install_signal_handlers():
    signal.signal(signal.SIGTERM,interruption)
    signal.signal(signal.SIGINT,interruption)

def finalize(out,status,save_status,recorder=None,env=None,app=None):
    errors=[]
    if recorder is not None:
        try:recorder.close(status.get('error'))
        except Exception as exc:errors.append('recorder: '+repr(exc))
        (Path(out)/'videos.json').write_text(json.dumps(recorder.records,indent=2))
    if env is not None:
        try:env.close()
        except Exception as exc:errors.append('environment: '+repr(exc))
    if errors:status.update(phase='failed',cleanup_errors=errors)
    status.update(artifacts_finalized=True,ended=time.time(),cleanup='app_close_pending')
    # SimulationApp.close may terminate Python without returning. Persist the
    # actual test outcome and closed recordings first; never infer process exit.
    save_status()
    if app is not None:app.app.close()
    status.update(cleanup='returned',cleanup_returned_at=time.time());save_status()
