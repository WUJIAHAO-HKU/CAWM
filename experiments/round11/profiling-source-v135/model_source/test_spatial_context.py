"""Minimal CPU architecture/gradient checks; no physics or optimizer updates."""
import unittest,torch
from full_model import SpatialVision,FullVisualQAWMContact,SPATIAL_CONTEXT,ARCHITECTURE
from Mini.contact_physics_v1.native_model.model import SharedVision
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
class SpatialContext(unittest.TestCase):
    def test_identity_initialization_preserves_original_features_and_random_stream(self):
        torch.manual_seed(0);old=SharedVision(5);old_rng=torch.get_rng_state()
        torch.manual_seed(0);new=SpatialVision(5);self.assertTrue(torch.equal(old_rng,torch.get_rng_state()))
        for name,tensor in old.state_dict().items():self.assertTrue(torch.equal(tensor,new.state_dict()[name]))
        image=torch.randint(0,256,(1,2,3,64,64),dtype=torch.uint8)
        old_global,old_heat=old(image);new_global,new_heat,raw=new.encode(image)
        self.assertTrue(torch.equal(old_global,new_global));self.assertTrue(torch.equal(old_heat,new_heat))
        self.assertTrue(torch.equal(raw.flatten(0,1),new.features(image.flatten(0,1).float()/255.)))
    def test_context_parameters_have_trainable_gradient_route(self):
        model=SpatialVision(5);image=torch.randint(0,256,(1,2,3,64,64),dtype=torch.uint8)
        global_feature,heat,raw=model.encode(image);(global_feature.square().mean()+heat.square().mean()).backward()
        self.assertGreater(float(model.context[-1].weight.grad.abs().max()),0)
        model.zero_grad(set_to_none=True)
        with torch.no_grad():model.context[-1].weight[0,0,0,0]=.1
        global_feature,heat,_=model.encode(image);(global_feature.square().mean()+heat.square().mean()).backward()
        self.assertTrue(torch.isfinite(model.context[0].weight.grad).all());self.assertGreater(float(model.context[0].weight.grad.abs().max()),0)
    def test_parameter_count_and_effective_receptive_field(self):
        model=FullVisualQAWMContact(NativeCubeModelConfig(keypoint_kernel_size=5))
        self.assertEqual(sum(p.numel() for p in model.vision.context.parameters()),5824)
        self.assertEqual(sum(p.numel() for p in model.parameters()),1098888)
        self.assertEqual(29+4*2*16+4*16,SPATIAL_CONTEXT['heatmap_receptive_field_px'])
        self.assertEqual(ARCHITECTURE,'qawm-contact-full-neural-visual-graph-context-v3')
if __name__=='__main__':torch.set_num_threads(1);unittest.main(verbosity=2)
