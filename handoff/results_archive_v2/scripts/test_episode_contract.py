"""Temporary recording-contract fixtures; never paper data or measured episodes."""
import unittest,tempfile,json,hashlib
from pathlib import Path
import numpy as np,h5py
from validate_episode import audit
ROOT=Path(__file__).resolve().parents[1]

class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
        spec=json.loads((ROOT/'specifications/recording_contract.json').read_text())
        self.dims=dict(T=2,Q=3,J=7,H=1,K=2,I=1,R=1)
        def make(rel,layout):
            with h5py.File(self.p/rel,'w') as f:
                for key,d in layout.items():
                    shape=tuple(x if isinstance(x,int) else self.dims[x[:-2]]+1 if x.endswith('+1') else self.dims[x] for x in d['shape'])
                    a=np.zeros(shape,dtype=d['dtype'])
                    if key.endswith('time_s'):a[:]=np.arange(len(a))*.1
                    if key in ['belief/state','physics/cube_state']:a[:,6]=1
                    if key.endswith('valid'):a[:]=True
                    if key in ['feasible']:a[:]=True
                    if key=='weights':a[:]=.5
                    f.create_dataset(key,data=a)
        make('streams.h5',spec['streams']);make('plan.h5',spec['planning_streams'])
        steps=[dict(control_index=i,observation_index=i,simulation_time_s=i*.1,H=1,K=2,I=1,
                    plan_origin='current',actual_backend_precision='FP32',execution_wall_time_s=.1,
                    peak_gpu_memory_bytes=10,plan_file='plan.h5') for i in range(2)]
        (self.p/'controls.jsonl').write_text('\n'.join(json.dumps(r) for r in steps))
        (self.p/'outcome.json').write_text(json.dumps(dict(data_origin='simulation',success_10um=False,success_5um=False,completed_control_steps=2)))
        self.m=dict(schema_version='1.0',data_origin='simulation',execution_source='model_closed_loop',episode_id='TEMP_FORMAT_FIXTURE_NOT_RESULTS',seed=0,
                    checkpoint_sha256='0'*64,code_sha256='0'*64,config_sha256='0'*64,dataset_manifest_sha256='0'*64,
                    dimensions={k:self.dims[k] for k in ['T','Q','J']},joint_names=list('abcdefg'),reward_term_names=['test'],
                    action_scaling={},criteria=dict(timeout_controls=300,stable_observation_s=1,target_tolerance_m=1e-5),files=[])
        self.hashes()
    def hashes(self):
        self.m['files']=[dict(path=rel,sha256=hashlib.sha256((self.p/rel).read_bytes()).hexdigest()) for rel in ['streams.h5','plan.h5','controls.jsonl','outcome.json']]
        (self.p/'manifest.json').write_text(json.dumps(self.m))
    def tearDown(self):self.tmp.cleanup()
    def test_valid_format(self):self.assertEqual(audit(self.p)['status'],'PASS')
    def test_duplicate_clock(self):
        with h5py.File(self.p/'streams.h5','r+') as f:f['observation/time_s'][:]=0
        self.hashes()
        with self.assertRaises(AssertionError):audit(self.p)
    def test_wrong_candidate_weights(self):
        with h5py.File(self.p/'plan.h5','r+') as f:f['weights'][:]=.8
        self.hashes()
        with self.assertRaises(AssertionError):audit(self.p)
    def test_invalid_quaternion(self):
        with h5py.File(self.p/'streams.h5','r+') as f:f['physics/cube_state'][:,3:7]=0
        self.hashes()
        with self.assertRaises(AssertionError):audit(self.p)
    def test_too_short_stability(self):
        (self.p/'outcome.json').write_text(json.dumps(dict(data_origin='simulation',success_10um=True,success_5um=False,completed_control_steps=2,
            stable_window_start_s=0,stable_window_end_s=.5,max_target_error_m=1e-6)))
        self.hashes()
        with self.assertRaises(AssertionError):audit(self.p)

if __name__=='__main__':unittest.main()
