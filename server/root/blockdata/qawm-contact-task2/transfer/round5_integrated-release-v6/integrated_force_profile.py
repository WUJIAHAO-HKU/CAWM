"""Explicit public motor cap and separate finite numerical reaction guard.

Legacy finger_max_force_n remains the hard guard alias in the serialized base
model cfg. It is not claimed to be the30nN motor limit. Restoring a checkpoint
requires this installer and the bound full-condition record.
"""
from dataclasses import dataclass,asdict
import hashlib,json,math
from pathlib import Path
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from fast_predictor import AcceleratedCAD

CONDITION_SHA256='a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8'

@dataclass(frozen=True)
class SplitForcePhysicsConfig(NativeCubeModelConfig):
    actuator_force_limit_n:float=30e-9
    hard_normal_reaction_guard_n:float=3e-6
    def validate(self):
        super().validate()
        if not (math.isfinite(self.actuator_force_limit_n) and math.isfinite(self.hard_normal_reaction_guard_n)
                and 0<self.actuator_force_limit_n<self.hard_normal_reaction_guard_n):
            raise ValueError('Separate motor cap and finite numerical reaction guard required')
        return self

def verify_condition(path):
    doc=json.loads(Path(path).read_text());actual=hashlib.sha256(json.dumps(doc['settings'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if actual!=CONDITION_SHA256 or doc.get('full_condition_sha256')!=actual:
        raise ValueError('Wrong/mutated full native condition')
    cfg=doc['settings']['declared_config']
    if cfg['grip_force_limit_n']!=30e-9 or cfg['finger_joint_stiffness_n_m']!=7.5:
        raise ValueError('Native actuator profile differs from frozen30nN condition')
    return doc

def prepare_force_matched_model(model,*,full_condition,backend='tensor',compile_geometry=False):
    doc=verify_condition(full_condition);declared=doc['settings']['declared_config']
    for name in ('finger_friction','table_friction','adhesion_range_m','finger_adhesion_peak_n','table_adhesion_peak_n'):
        expected=declared['ball_friction'] if name in ('finger_friction','table_friction') else declared[name]
        if not math.isclose(getattr(model.cfg,name),expected,rel_tol=1e-12,abs_tol=1e-20):raise ValueError('Declared model prior mismatch:'+name)
    for name,expected in (('cube_half_side_m',declared['ball_radius_m']),('cube_density_kg_m3',declared['ball_density_kg_m3']),('dt_s',1/declared['control_hz'])):
        if not math.isclose(getattr(model.cfg,name),expected,rel_tol=1e-12,abs_tol=1e-20):raise ValueError('Model/native physical prior mismatch:'+name)
    cfg=SplitForcePhysicsConfig(**dict(asdict(model.cfg),finger_max_force_n=3e-6),
        actuator_force_limit_n=declared['grip_force_limit_n'],hard_normal_reaction_guard_n=3e-6).validate()
    from cad_needle_physics import __file__ as cad_source
    model.physics=AcceleratedCAD(cfg,Path(__file__).parent/'declared-robot-colliders.json',backend,compile_geometry)
    # FrozenCAD may set its legacy alias; the two separate profile fields must survive.
    if model.physics.cfg.actuator_force_limit_n!=30e-9 or model.physics.cfg.hard_normal_reaction_guard_n!=3e-6:
        raise RuntimeError('Underlying CAD constructor lost explicit force semantics')
    model.force_profile=dict(full_condition_sha256=CONDITION_SHA256,
        actuator_force_limit_n=30e-9,hard_normal_reaction_guard_n=3e-6,
        hard_guard_semantics='Finite numerical bound, not a hardware motor force limit; any hit invalidates this diagnostic',
        checkpoint_requires='Explicit prepare_force_matched_model with the same full condition',
        effective_physics_config=asdict(model.physics.cfg))
    model.transition_geometry_semantics='declared_cad_24slab_sat_implicit_spring_v5_split_force_profile_v1'
    return model
