"""Declared synthetic SI parameters for the independent micro pick/place scene."""
from dataclasses import dataclass, asdict
import math
import numpy as np

@dataclass(frozen=True)
class SceneConfig:
    schema: str = 'micro-contact-scene-v1'
    radius_m: float = 25e-6
    density_kg_m3: float = 2500.0
    fingertip_radius_m: float = 15e-6
    fingertip_mass_kg: float = 1e-9
    physics_hz: int = 1000
    control_hz: int = 10
    length_unit_m: float = 1e-3
    mass_unit_kg: float = 1e-9
    max_translation_speed_m_s: float = 20e-6
    max_yaw_speed_rad_s: float = 0.1
    max_aperture_speed_m_s: float = 50e-6
    aperture_min_m: float = 5e-6
    aperture_max_m: float = 130e-6
    servo_stiffness_n_m: float = 2e-4
    servo_damping_n_s_m: float = 8e-7
    servo_force_limit_n: float = 2e-7
    adhesion_range_m: float = 2e-6
    table_adhesion_n: float = 2e-9
    finger_adhesion_n: float = 4e-9
    contact_offset_m: float = 0.1e-6
    friction: float = 0.6
    restitution: float = 0.0
    air_viscosity_pa_s: float = 1.8e-5
    max_depenetration_velocity_m_s: float = .01
    image_size: int = 512
    episode_steps: int = 300
    source_x_m: float = -50e-6
    target_x_m: float = 50e-6
    workspace_xy_m: float = 180e-6
    workspace_z_min_m: float = 17e-6
    workspace_z_max_m: float = 180e-6

    @property
    def object_mass_kg(self):
        return 4.0/3.0 * math.pi * self.radius_m**3 * self.density_kg_m3

    @property
    def dt(self): return 1.0/self.physics_hz

    def validate(self):
        if self.physics_hz % self.control_hz: raise ValueError('Integral control decimation required')
        if self.aperture_min_m >= self.aperture_max_m: raise ValueError('Invalid aperture bounds')
        if self.physics_hz < 500: raise ValueError('Microscale timestep requires qualification >=500Hz')
        if self.image_size < 256: raise ValueError('Insufficient pilot RGB resolution')
        return self

    def manifest(self):
        d=asdict(self); d['object_mass_kg']=self.object_mass_kg
        d['parameter_provenance']='declared synthetic material/controller assumptions; not measured calibration'
        d['robot']='visual scaled robot-arm proxy with two dynamic finite-force fingertip actors'
        d['robot_arm_visual']='Mini Franka-inspired kinematic links; non-colliding render layer only'
        d['robot_arm_collision_enabled']=False
        d['bead_visual_material']={'style':'steel-like metal','metallic':.96,'roughness':.17,'micro_inclusions':8,'physics_material_unchanged':True}
        return d

def commanded_fingertips(center, yaw, aperture, radius):
    offset=(aperture/2+radius)*np.array([np.cos(yaw),np.sin(yaw),0.])
    return np.stack([np.asarray(center)-offset,np.asarray(center)+offset])

def finite_servo_forces(position, velocity, target, cfg):
    force=cfg.servo_stiffness_n_m*(np.asarray(target)-position)-cfg.servo_damping_n_s_m*velocity
    norms=np.linalg.norm(force,axis=-1,keepdims=True)
    return force*np.minimum(1.,cfg.servo_force_limit_n/np.maximum(norms,1e-30))

def cohesive_pair_force(gap, normal, peak_force, interaction_range):
    """Independent environment law: finite-range attraction; no predictor import."""
    if gap >= interaction_range: return np.zeros(3)
    u=max(0.,float(gap))/interaction_range
    return -peak_force*(1-u)**2*np.asarray(normal)
