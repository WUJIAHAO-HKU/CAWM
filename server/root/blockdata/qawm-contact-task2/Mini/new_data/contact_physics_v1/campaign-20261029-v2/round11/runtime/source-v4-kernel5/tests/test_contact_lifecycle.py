import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('contact_lifecycle',Path(__file__).parents[1]/'Mini/contact_physics_v1/lifecycle.py')
lifecycle=importlib.util.module_from_spec(spec);spec.loader.exec_module(lifecycle)

def test_artifacts_status_saved_before_isaac_exit(tmp_path):
    events=[];status={'phase':'complete'}
    class Recorder:
        records=[{'status':'complete','frames':2}]
        def close(self,error):events.append('video_close')
    class App:
        def close(self):
            assert json.loads((tmp_path/'status.json').read_text())['phase']=='complete'
            assert (tmp_path/'videos.json').exists()
            raise SystemExit(0)
    def save():
        events.append('save');(tmp_path/'status.json').write_text(json.dumps(status))
    with pytest.raises(SystemExit):
        lifecycle.finalize(tmp_path,status,save,Recorder(),SimpleNamespace(close=lambda:events.append('env_close')),SimpleNamespace(app=App()))
    assert events==['video_close','env_close','save']
    assert status['artifacts_finalized'] and status['cleanup']=='app_close_pending'

def test_signal_becomes_catchable_failure():
    with pytest.raises(lifecycle.TestInterrupted,match='signal 15'):
        lifecycle.interruption(15,None)

def test_failed_run_preserves_partial_recording(tmp_path):
    received=[];status={'phase':'failed','error':'interrupted'}
    recorder=SimpleNamespace(records=[{'status':'partial_failure'}],close=lambda error:received.append(error))
    lifecycle.finalize(tmp_path,status,lambda:None,recorder)
    assert received==['interrupted'] and status['phase']=='failed'
    assert json.loads((tmp_path/'videos.json').read_text())[0]['status']=='partial_failure'
