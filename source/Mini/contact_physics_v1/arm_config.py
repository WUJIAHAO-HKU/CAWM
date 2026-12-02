"""Review-only native Mini arm scene; independent from prior micro model inputs."""
from dataclasses import dataclass, asdict
import math

@dataclass(frozen=True)
class ArmSceneConfig:
    project_root: str = '/opt/data/private/qawm_assembly'
    physics_hz: int = 1000
    control_hz: int = 10
    physics_length_unit_m: float = .001
    physics_mass_unit_kg: float = 1e-6
    robot_scale: float = .0125
    table_scale: float = .0125
    object_shape: str = 'cube'
    support_cube_size_m: float = 350e-6
    ball_radius_m: float = 25e-6
    ball_density_kg_m3: float = 7800.
    ball_friction: float = .6
    ball_restitution: float = 0.
    ball_metallic: float = .95
    ball_roughness: float = .26
    grip_force_limit_n: float = 3e-6
    finger_joint_stiffness_n_m: float = 7.5
    finger_joint_damping_n_s_m: float = .173
    arm_servo_mode: str = 'ideal-reference'
    finger_inertial_model: str = 'legacy'
    physics_rate_contact_audit: bool = False
    closed_aperture_m: float = 52.508729e-6
    adhesion_mode: str = 'off'
    adhesion_range_m: float = .5e-6
    adhesion_overlap_tolerance_m: float = .1e-6
    table_adhesion_peak_n: float = 2e-9
    finger_adhesion_peak_n: float = 4e-9
    arm_joint_stiffness_nm_rad: float = 10.
    arm_joint_damping_nm_s_rad: float = .002
    max_translation_speed_m_s: float = 200e-6
    max_yaw_speed_rad_s: float = .1
    max_aperture_speed_m_s: float = 200e-6
    image_size: int = 512
    solver_velocity_iterations: int = 1
    max_depenetration_velocity_m_s: float = .001
    contact_offset_m: float = .1e-6
    table_collision_mode: str = 'analytic-box'
    initial_ball_gap_m: float = .1e-6
    needle_sdf_resolution: int = 1024
    finger_cfm_scale: float = None
    source_position_m: tuple = None
    target_offset_m: tuple = (150e-6, 0., 0.)

    @property
    def dt(self): return 1./self.physics_hz
    @property
    def ball_mass_kg(self):
        volume=(2*self.ball_radius_m)**3 if self.object_shape=='cube' else 4./3.*math.pi*self.ball_radius_m**3
        return volume*self.ball_density_kg_m3
    @property
    def object_inertia_kg_m2(self):
        return self.ball_mass_kg*(2*self.ball_radius_m)**2/6 if self.object_shape=='cube' else .4*self.ball_mass_kg*self.ball_radius_m**2
    def validate(self):
        if self.finger_inertial_model not in ('legacy','mesh-composite'): raise ValueError('Unknown finger inertial model')
        if self.arm_servo_mode not in ('ideal-reference','dynamic-drive'): raise ValueError('Unknown arm servo mode')
        if self.adhesion_mode not in ('off','synthetic-finite-range'): raise ValueError('Unknown adhesion mode')
        if self.adhesion_range_m <= 0 or self.adhesion_overlap_tolerance_m < 0 or self.table_adhesion_peak_n < 0 or self.finger_adhesion_peak_n < 0: raise ValueError('Invalid adhesion parameters')
        if self.contact_offset_m <= 0: raise ValueError('Positive contact detection offset required')
        if self.adhesion_mode!='off' and self.contact_offset_m<self.adhesion_range_m: raise ValueError('Contact detection offset must cover adhesion range')
        if self.closed_aperture_m <= 2*self.ball_radius_m: raise ValueError('Closed aperture must clear object width')
        if self.object_shape not in ('sphere','cube'): raise ValueError('Unknown object shape')
        if self.support_cube_size_m<0: raise ValueError('Negative support size')
        if self.support_cube_size_m and self.support_cube_size_m<=2*self.ball_radius_m: raise ValueError('Support must exceed object size')
        if self.support_cube_size_m and max(abs(v) for v in self.target_offset_m[:2])+2*self.ball_radius_m>=self.support_cube_size_m: raise ValueError('Source and target must fit on support')
        if self.needle_sdf_resolution not in (1024,2048): raise ValueError('Unsupported diagnostic SDF resolution')
        if self.finger_cfm_scale is not None and not 0<=self.finger_cfm_scale<=1: raise ValueError('Invalid CFM scale')
        if self.table_collision_mode not in ('native-convex','analytic-box','triangle-mesh'): raise ValueError('Unknown table collision mode')
        if self.initial_ball_gap_m<0: raise ValueError('Initial penetration is not a valid reset')
        if not 1<=self.solver_velocity_iterations<=255: raise ValueError('Invalid solver iteration count')
        if self.physics_hz % self.control_hz: raise ValueError('Integral control decimation required')
        if not 5e-6 <= self.ball_radius_m <= 100e-6: raise ValueError('Ball radius outside declared Mini review range')
        if self.ball_density_kg_m3 <= 0: raise ValueError('Positive density required')
        return self
    def manifest(self):
        result=asdict(self)
        result.update(schema='native-mini-arm-object-review-v2',ball_mass_kg=self.ball_mass_kg,object_mass_kg=self.ball_mass_kg,
            object_size_m=[2*self.ball_radius_m]*3,object_inertia_kg_m2=self.object_inertia_kg_m2,
            legacy_ball_fields='ball_radius_m is cube half-side; ball_mass_kg aliases object mass',
            scope='Scene review and isolated scripted diagnostics only; no training/model evaluation',
            robot_asset='Mini/assets/runtime/franka_mini.usd',table_asset='Mini/assets/runtime/table/table.usd',
            actuation=self.arm_servo_mode+' arm servo; dynamic finger joints and free object',
            material_provenance='Declared steel-like appearance/density, not measured contact calibration',
            microphysics=dict(adhesion_enabled=self.adhesion_mode != 'off',
                contact_model=('Native PhysX contact/friction plus bounded finite-range cohesive attraction'
                               if self.adhesion_mode != 'off' else 'Native dry PhysX contact and friction'),
                van_der_waals=False,capillary=False,electrostatic=False,material_calibrated=False,
                object_weight_n=self.ball_mass_kg*9.81,
                scope=('Microscale dimensions with a synthetic cohesive-zone proxy; not a material calibration'
                       if self.adhesion_mode != 'off' else 'Microscale dimensions only; not qualified micro-adhesion dynamics')),
            adhesion=dict(mode=self.adhesion_mode,enabled=self.adhesion_mode != 'off',range_m=self.adhesion_range_m,
                solver_overlap_tolerance_m=self.adhesion_overlap_tolerance_m,
                table_peak_n=self.table_adhesion_peak_n,finger_peak_n=self.finger_adhesion_peak_n,
                law='finite-range quadratic attraction; only tolerates the declared small solver overlap bound',
                provenance='synthetic diagnostic parameters; no material pull-off calibration'),
            effective_contact_offset_m=self.contact_offset_m,
            old_micro_model_compatible=False,training_authorized=False)
        return result
