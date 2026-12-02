"""CPU regression tests; synthetic fixtures are never exported as trained allocators."""
import unittest
from types import SimpleNamespace
import torch
from learned_allocator import LearnedAllocator, NoFeasibleConfiguration, features, FEATURE_NAMES, UtilityRegressor


class UtilityFixture(torch.nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('mean',torch.zeros(len(FEATURE_NAMES)))
    def forward(self,x,c):
        # Fixture tests selection mechanics only, not the learned model's quality.
        return c[:,2]*x[:,0]+c[:,1]*(1-x[:,0])


class TestAllocator(unittest.TestCase):
    def setUp(self):
        self.a=LearnedAllocator.__new__(LearnedAllocator)
        self.a.model=UtilityFixture()
        self.a.catalogue=[dict(id='half',profile='FP16',horizon=5,candidates=16,iterations=1,
                               remaining_p95_seconds=5,reserve_seconds=1,peak_resident_bytes=200),
                          dict(id='int',profile='W8A8',horizon=3,candidates=8,iterations=1,
                               remaining_p95_seconds=3,reserve_seconds=1,peak_resident_bytes=100)]
        self.x=torch.zeros(len(FEATURE_NAMES))

    def test_scores_not_stage_labels(self):
        self.assertEqual(self.a.select(self.x,remaining_seconds=20,memory_bytes=300)[0]['id'],'half')
        self.x[0]=1
        self.assertEqual(self.a.select(self.x,remaining_seconds=20,memory_bytes=300)[0]['id'],'int')

    def test_time_filter(self):
        self.assertEqual(self.a.select(self.x,remaining_seconds=4.5,memory_bytes=300)[0]['id'],'int')

    def test_memory_filter(self):
        self.assertEqual(self.a.select(self.x,remaining_seconds=20,memory_bytes=150)[0]['id'],'int')

    def test_empty_catalogue(self):
        with self.assertRaises(NoFeasibleConfiguration):
            self.a.select(self.x,remaining_seconds=1,memory_bytes=300)

    def test_finite_public_features(self):
        b=SimpleNamespace(event_logits=torch.zeros(1,3,3),hidden=torch.zeros(1,128),
            geometry_valid=torch.ones(1,2,dtype=torch.bool),velocity_valid=torch.ones(1,1,dtype=torch.bool),
            physical=SimpleNamespace(object_position_m=torch.zeros(1,3)),goal_position_m=torch.ones(1,3)*1e-4)
        value=features(b,remaining_seconds=20,memory_bytes=2**30,recent={})
        self.assertEqual(value.shape,(len(FEATURE_NAMES),))
        b.event_logits[0,0,0]=float('nan')
        with self.assertRaises(ValueError):features(b,remaining_seconds=20,memory_bytes=2**30,recent={})

    def test_regressor_gradient(self):
        m=UtilityRegressor()
        x=torch.randn(8,len(FEATURE_NAMES));c=torch.randn(8,5)
        m(x,c).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

if __name__=='__main__':unittest.main()
