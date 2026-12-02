"""Behavioral tests for data integrity, projection, causal timing and encoding."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import task1_visualize as v
from make_test_fixture import create

class ToolkitTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='qawm-video-test-')
        self.root=Path(self.tmp.name);self.run=create(self.root/'输入数据')

    def tearDown(self):self.tmp.cleanup()

    def modify_events(self,fn):
        f=self.run/'events.jsonl';rows=v.read_jsonl(f);fn(rows)
        f.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8')

    def test_fixture_requires_explicit_flag(self):
        with self.assertRaisesRegex(ValueError,'allow-test-data'):v.validate(self.run)
        result=v.validate(self.run,allow_test_data=True)[-1]
        self.assertEqual(result['component_events'],dict(belief=2,rollout=2,budget=2,probe=2))

    def test_projection_world_camera_convention(self):
        c=np.eye(4);c[:3,3]=[1,2,3]
        uv,visible=v.project([[1,2,4],[1.5,2.25,4],[1,2,2]],{'K':[[100,0,320],[0,100,240],[0,0,1]],'camera_to_world':c.tolist()})
        np.testing.assert_allclose(uv[:2],[[320,240],[370,265]])
        self.assertEqual(visible.tolist(),[True,True,False])

    def test_missing_probe_never_zero_filled(self):
        self.modify_events(lambda rows:[r.pop('probe') for r in rows])
        with self.assertRaisesRegex(ValueError,'Missing recorded tensors: probe'):v.validate(self.run,allow_test_data=True)
        report=v.validate(self.run,True,True)[-1];self.assertEqual(report['missing'],['probe'])

    def test_budget_shape_mismatch(self):
        self.modify_events(lambda rows:rows[0]['budget'].update(H=10))
        with self.assertRaisesRegex(ValueError,'Budget K/H differs'):v.validate(self.run,allow_test_data=True)

    def test_invalid_selected_candidate(self):
        self.modify_events(lambda rows:rows[0]['rollout'].update(selected_index=2))
        with self.assertRaisesRegex(ValueError,'Selected candidate is rejected'):v.validate(self.run,allow_test_data=True)

    def test_future_observation_rejected(self):
        self.modify_events(lambda rows:rows[0].update(frame_id=5))
        with self.assertRaisesRegex(ValueError,'observation from future'):v.validate(self.run,allow_test_data=True)

    def test_probe_different_checkpoint_rejected(self):
        self.modify_events(lambda rows:rows[0]['probe'].update(weights_sha256='0'*64))
        with self.assertRaisesRegex(ValueError,'different checkpoint'):v.validate(self.run,allow_test_data=True)

    def test_three_videos_and_causal_availability(self):
        seen=[];original=v.render_graph
        def graph(im,e,t,*args):
            seen.append((t,None if e is None else e['available_t_s']))
            if e is not None:self.assertLessEqual(e['available_t_s'],t+1e-9)
            return original(im,e,t,*args)
        a=argparse.Namespace(input=str(self.run),output=str(self.root/'视频'),allow_missing=False,allow_test_data=True,
                             fps=5.,playback_speed=1.,display_time_scale=1.,max_frames=None,crf=26)
        with patch.object(v,'render_graph',graph):v.render(a)
        receipt=json.loads((self.root/'视频/render_receipt.json').read_text())
        self.assertIsNone(seen[0][1]);self.assertEqual(seen[-1][1],.8)
        self.assertAlmostEqual(receipt['output_final_sim_s'],1.2)
        self.assertEqual(len(receipt['outputs']),3)
        self.assertTrue(all(x['decoded_frames']==receipt['output_frames'] for x in receipt['outputs']))
        self.assertEqual(receipt['display_time_scale'],1.)

if __name__=='__main__':unittest.main(verbosity=2)
