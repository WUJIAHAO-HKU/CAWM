"""Negative controls ensure altered data are rejected; temp copy only."""
from pathlib import Path
import tempfile,shutil,json,unittest
from validate import validate,ROOT

class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'archive'
        shutil.copytree(ROOT,self.root,ignore=shutil.ignore_patterns('reproduced','__pycache__'))
    def tearDown(self):self.tmp.cleanup()
    def test_clean(self):self.assertEqual(validate(self.root)['status'],'PASS')
    def test_measured_gate(self):self.assertEqual(validate(self.root,True)['status'],'FAIL')
    def test_changed_rate(self):
        p=self.root/'synthetic/aggregates/metrics.jsonl';lines=p.read_text().splitlines();r=json.loads(lines[0]);r['value']+=1;lines[0]=json.dumps(r);p.write_text('\n'.join(lines))
        self.assertEqual(validate(self.root)['status'],'FAIL')
    def test_wrong_pair_count(self):
        p=self.root/'synthetic/pairs/counts.json';r=json.loads(p.read_text());r[0]['counts']['both correct']+=1;p.write_text(json.dumps(r))
        self.assertEqual(validate(self.root)['status'],'FAIL')
    def test_source_masquerade(self):
        p=self.root/'synthetic/aggregates/metrics.jsonl';p.write_text(p.read_text().replace('"synthetic"','"simulation"'))
        self.assertEqual(validate(self.root)['status'],'FAIL')
    def test_missing_file(self):
        (self.root/'source_snapshot/qawm-contact-paper-cvpr2026/main.pdf').unlink()
        self.assertEqual(validate(self.root)['status'],'FAIL')

if __name__=='__main__':unittest.main()
