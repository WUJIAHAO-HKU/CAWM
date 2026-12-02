import importlib.util
from pathlib import Path
import numpy as np
import pytest

PATH = Path(__file__).parents[1] / 'Mini/contact_physics_v1/adhesion.py'
spec = importlib.util.spec_from_file_location('contact_adhesion_test', PATH)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def test_finite_adhesion_is_attractive_and_bounded():
    magnitude, force = module.finite_adhesion_force(.25e-6, [0., 1., 0.], 4e-9, .5e-6)
    assert np.isclose(magnitude, 1e-9)
    assert np.allclose(force, [0., -1e-9, 0.])


def test_adhesion_is_off_outside_range_and_inside_overlap():
    for gap in [-1e-9, .500001e-6]:
        magnitude, force = module.finite_adhesion_force(gap, [0., 0., 1.], 4e-9, .5e-6)
        assert magnitude == 0 and np.allclose(force, 0.)


def test_overlap_tolerance_never_bridges_micrometer_penetration():
    magnitude, force = module.finite_adhesion_force(-.05e-6,[0.,1.,0.],4e-9,.5e-6,.1e-6)
    assert np.isclose(magnitude,4e-9) and np.allclose(force,[0.,-4e-9,0.])
    magnitude, force = module.finite_adhesion_force(-.2e-6,[0.,1.,0.],4e-9,.5e-6,.1e-6)
    assert magnitude==0 and np.allclose(force,0.)


def test_adhesion_rejects_invalid_normal():
    with pytest.raises(ValueError):
        module.finite_adhesion_force(0., [0., 0., 0.], 1e-9, 1e-6)


def test_finger_adhesion_pair_conserves_force_and_moment():
    pair=module.pair_adhesion_wrenches(.1e-6,[0.,2.,0.],[0.,0.,0.],[0.,4.,0.],
        [0.,1.,0.],4e-9,.5e-6)
    assert np.allclose(pair['object_force_n']+pair['other_force_n'],0.)
    moment=np.cross([0.,0.,0.],pair['object_force_n'])+pair['object_torque_nm']
    moment+=np.cross([0.,4.,0.],pair['other_force_n'])+pair['other_torque_nm']
    assert np.allclose(moment,0.,atol=1e-24)


def test_config_discloses_microscale_adhesion_is_unqualified():
    spec = importlib.util.spec_from_file_location('arm_config_adhesion_test', PATH.parents[0] / 'arm_config.py')
    cfg_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(cfg_module)
    cfg = cfg_module.ArmSceneConfig(adhesion_mode='synthetic-finite-range',contact_offset_m=.5e-6).validate()
    assert cfg.manifest()['microphysics']['adhesion_enabled'] is False
    assert cfg.manifest()['adhesion']['enabled'] is True
    assert 'synthetic' in cfg.manifest()['adhesion']['provenance']
    with pytest.raises(ValueError,match='cover adhesion range'):
        cfg_module.ArmSceneConfig(adhesion_mode='synthetic-finite-range').validate()
