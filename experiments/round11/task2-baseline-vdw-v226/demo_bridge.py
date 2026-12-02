"""Actual B2 Isaac bridge. Import is inert; SDK starts only in create_bridge.



This module owns no model/fitter/action optimizer. Private truth is isolated to

unchanged initialization/full-rate QA and the endpoint evaluator.

"""

import dataclasses,importlib.util,json,os,shutil,sys,time

from pathlib import Path

from evaluation_contract import atomic_json,sha,verify_file





def _isolated_runtime_directory(parent,worker_pid):

    import tempfile

    parent=Path(parent);parent.mkdir(parents=True,exist_ok=True)

    return Path(tempfile.mkdtemp(prefix=str(worker_pid)+'-',dir=str(parent)))





class NativeControlFailure(RuntimeError):

    def __init__(self,error,qa):

        super().__init__(str(error));self.qa_failure=True;self.qa=qa





class NativeBridge:

    def __init__(self,*,plan,output):

        self.plan=plan;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)

        self.app=None;self.env=None;self.trace=None;self.last_diagnostic=None;self.last_qa=None

        if plan.get('_outer_device_lease_held') is not True:

            raise RuntimeError('Evaluation owner must hold the shared native queue lease')

        # All fields are frozen source/calibration/reset declarations, not new runtime priors.

        from diagnostic_policy import verify_source as verified_source,import_file

        root=verified_source(plan['native_scene'])

        sensor_path=verify_file(plan['sensor_contract']);self.sensor=json.loads(sensor_path.read_text())

        self.sensor_contract_sha256=sha(sensor_path)

        reset_path=verify_file(plan['reset_catalogue']);self.catalogue=json.loads(reset_path.read_text())

        reset_contract=json.loads(verify_file(plan['reset_contract']).read_text())

        self.full_native_condition_sha256=plan['full_native_condition_sha256']

        if self.sensor['physical_parent_full_condition_sha256']!=self.full_native_condition_sha256:

            raise ValueError('Sensor and physical parent differ')

        if reset_contract['catalogue_sha256']!=plan['reset_catalogue']['sha256'] or reset_contract['camera_condition_sha256']!=self.sensor_contract_sha256:

            raise ValueError('Reset catalogue or camera differs from frozen reset contract')

        scene_path=root/'scene-config.json';sensor_copy=root/'sensor-contract.json'

        if sha(sensor_copy)!=self.sensor_contract_sha256:

            raise ValueError('Native source uses another B2 camera')

        declared=json.loads(scene_path.read_text())

        if (declared['physics_hz'],declared['control_hz'],declared['grip_force_limit_n'])!=(600,10,3e-8):

            raise ValueError('Native physical/action condition changed')

        project=Path(plan['native_project_root'])

        from isaaclab.app import AppLauncher

        runtime=_isolated_runtime_directory('/tmp/qawm-formal-independent-evaluation',os.getpid())

        shutil.copyfile(project/'envs/isaac-glibc235/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/user.config.json',runtime/'user.config.json')

        kit=(' --allow-root --/log/file='+str(self.output/'isaac.kit.log')+' --portable-root '+str(runtime)

             +' --/app/userConfigPath='+str(runtime/'user.config.json')+' --/app/settings/persistent=false'

             +' --/UJITSO/datastore/localCachePath='+str(runtime/'DerivedDataCache')+' --/UJITSO/datastore/allowHubDataStore=false')

        self.app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0','kit_args':kit})

        try:

            import numpy as np

            self.np=np

            source=root/'source/contact_physics_v1'

            if 'contact_physics_v1' in sys.modules:

                raise RuntimeError('Fresh native worker required; scene package already imported')

            sys.path.insert(0,str(project/'Mini'))

            spec=importlib.util.spec_from_file_location('contact_physics_v1',source/'__init__.py',submodule_search_locations=[str(source)])

            module=importlib.util.module_from_spec(spec);sys.modules['contact_physics_v1']=module;spec.loader.exec_module(module)

            from contact_physics_v1.arm_config import ArmSceneConfig

            from contact_physics_v1.arm_environment import ArmBallEnv

            from contact_physics_v1.native_tip_proxy import apply_proxy,check_contact_buffers

            from contact_physics_v1.exploration_curricula import initial_geometry_audit

            from contact_physics_v1.operating_envelope import physics_violation,_rotation

            from contact_physics_v1.effective_physics import save_effective_physics,effective_settings_payload

            from Mini.contact_physics_v1.native_model.adapter import NativeArmObservationAdapter

            from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig

            import cad_needle_physics

            import inspect,textwrap

            normalize_source=textwrap.dedent(inspect.getsource(ArmBallEnv._normalize_masses))

            normalize_source=normalize_source.replace(

                'torch.allclose(actual_inertia[:,other],original_inertia[:,other],rtol=1e-5,atol=1e-10)',

                'bool(torch.all(torch.linalg.vector_norm(actual_inertia[:,other]-original_inertia[:,other],dim=-1) <= 1e-6*torch.linalg.vector_norm(original_inertia[:,other],dim=-1)))')

            ns=dict(ArmBallEnv._normalize_masses.__globals__)

            exec(normalize_source,ns)

            ArmBallEnv._normalize_masses=ns['_normalize_masses']

            validate_source=textwrap.dedent(inspect.getsource(ArmSceneConfig.validate)).replace('1<=self.solver_velocity_iterations','0<=self.solver_velocity_iterations')

            validate_ns=dict(ArmSceneConfig.validate.__globals__);exec(validate_source,validate_ns)

            ArmSceneConfig.validate=validate_ns['validate']

            init_source=textwrap.dedent(inspect.getsource(ArmBallEnv.__init__)).replace(

                'sim_cfg.physx.solve_articulation_contact_last=True',

                'sim_cfg.physx.solve_articulation_contact_last=True\n    sim_cfg.physx.solver_type=1')

            init_ns=dict(ArmBallEnv.__init__.__globals__);exec(init_source,init_ns)

            ArmBallEnv.__init__=init_ns['__init__']

            cfg=ArmSceneConfig(**{f.name:declared[f.name] for f in dataclasses.fields(ArmSceneConfig) if f.name in declared}).validate()

            cfg=dataclasses.replace(cfg,solver_velocity_iterations=0,physics_hz=1200,

                arm_joint_stiffness_nm_rad=0.,arm_joint_damping_nm_s_rad=0.,finger_cfm_scale=.025,

                finger_inertial_model='mesh-composite',ball_friction=.9)

            self.env=ArmBallEnv(cfg)

            # Retain the original SDF collision to test whether seams in the

            # 48-slab proxy contribute to the observed sliding instability.

            atomic_json(self.output/'runtime-proxy-audit.json',dict(

                proxy_applied=False,collision='Original SDF needle tips',

                reason='Isolated release diagnostic uses the original collision surface'))

            reference=json.loads(verify_file(plan['native_physics_reference']).read_text())

            actual=save_effective_physics(self.env,self.output/'effective-physics.json')

            if reference.get('schema')=='qawm-full-native-condition-v1':

                matched=actual['effective_settings_sha256']==reference['settings']['solver_and_timestep_sha256']

            else:matched=effective_settings_payload(actual)==effective_settings_payload(reference)

            atomic_json(self.output/'DEMO_SOLVER_OVERRIDE.json',dict(

                scope='Isolated scripted demonstration; not formal evaluation',

                synthetic_surface_friction=.9,material_calibrated=False,

                formal_parent_match=matched,solver_type='TGS',solver_velocity_iterations=0,physics_hz=1200,

                finger_cfm_scale=.025,original_finger_cfm_scale=declared.get('finger_cfm_scale'),

                collision_representation='Original SDF tips; convex slab proxy disabled',

                finger_inertial_model='mesh-composite',

                arm_actuation='Bounded prescribed joint motion; redundant arm drives disabled',

                reason='Remove competing stiff arm drives from the existing ideal-reference servo; retain physical fingers, particle and adhesion',

                original_solver_velocity_iterations=declared['solver_velocity_iterations']))

            phase=import_file('private_phase_geometry_qa',plan['phase_geometry_reference'])

            self.geometry=phase.PhaseGeometryQA(self.env,verify_file(plan['declared_robot_CAD']),cad_needle_physics)

            self.adapter=NativeArmObservationAdapter(NativeCubeModelConfig(**plan['_model_config']),episode_steps=plan['decisions'])

            self.initial_geometry_audit=initial_geometry_audit;self.physics_violation=physics_violation

            self.rotation=_rotation;self.active=False;self.last_phase=None;self._tick=self.env._physics_tick

            def guarded_tick(action):

                self._tick(action);buffers=check_contact_buffers(self.env)

                if not self.active:return

                state=self.geometry.snapshot('after_formal_evaluation_physics_call');self.last_phase=state

                q=self.last_qa;q['ticks']+=1

                q['minimum_outer_CAD_gap_m']=min(q['minimum_outer_CAD_gap_m'],*state['actual_outer_CAD_gap_m'])

                q['minimum_support_gap_m']=min(q['minimum_support_gap_m'],state['support_plane_gap_m'])

                q['original_mesh_crossing_ticks']+=int(any(not x['clear'] for x in state['original_mesh_surface_intersection']))

                self.trace.write(json.dumps(dict(episode_id=self.env.episode_id,control=self.control,

                    effective_action=action.tolist(),after=state,contact_buffers=buffers))+'\n')

            self.env._physics_tick=guarded_tick

            atomic_json(self.output/'bridge-bindings.json',dict(sensor_sha256=self.sensor_contract_sha256,

              native_scene_sha256=plan['native_scene']['sha256'],reset_catalogue_sha256=plan['reset_catalogue']['sha256'],

              physical_parent_condition_sha256=self.full_native_condition_sha256,SDK_started=True,

              scripted_actions=True,physics_subsampling=False,private_truth_to_script=True,

              learned_policy=False,

              reset_contract=reset_contract))

        except BaseException:

            self.close();raise



    def _reset_row(self,seed):

        # Catalogue schema is read explicitly; no sampling/visibility retries here.

        rows=self.catalogue.get('episodes',self.catalogue.get('resets',self.catalogue.get('entries',[])))

        if not isinstance(rows,list):raise ValueError('Literal reset catalogue entries required')

        found=[r for r in rows if int(r.get('episode_seed',r.get('seed',r.get('episode_id',-1))))==int(seed)]

        if len(found)!=1:raise ValueError('Registered literal reset not found exactly once')

        row=found[0]

        expected_split='final_closed_loop' if self.plan['split']=='final_test' else self.plan['split']

        if row.get('split')!=expected_split:

            raise ValueError('Reset catalogue split mismatch')

        registered=self.plan.get('episode_seeds')

        if not isinstance(registered,list) or int(seed) not in registered:

            raise ValueError('Seed is outside this explicitly registered development plan')

        kwargs=row['reset_kwargs']

        if set(kwargs)!= {'hand_offset_m','aperture_m','object_offset_xy_m'}:

            raise ValueError('No additional yaw/target/pose reset interface permitted')

        return kwargs



    def reset(self,seed):

        if self.trace is not None:self.trace.close()

        self.episode_dir=self.output/str(seed);self.episode_dir.mkdir(exist_ok=False)

        self.trace=(self.episode_dir/'private-full-rate-QA.jsonl').open('w')

        kwargs=self._reset_row(seed)

        self.control=0;self.last_phase=None;self.last_qa=None

        self.last_diagnostic=self.env.reset(seed=int(seed),**kwargs)

        initial=self.initial_geometry_audit(self.env)

        atomic_json(self.episode_dir/'private-initial-diagnostic.json',self.last_diagnostic)

        atomic_json(self.episode_dir/'private-initial-geometry.json',initial)

        atomic_json(self.episode_dir/'literal-reset.json',dict(seed=seed,reset_kwargs=kwargs,

            reset_catalogue_sha256=self.plan['reset_catalogue']['sha256'],online_selection=False))

        if initial['clear'] is not True:raise RuntimeError('Registered initial CAD QA failed; no resampling')

        self.source_center=self.np.asarray(self.last_diagnostic['object_position_m']).copy()

        self.goal_center=self.env.source_position_m+self.np.asarray(self.env.cfg.target_offset_m)

        return self.adapter.observe(self.env)



    def endpoint_context(self):

        return dict(goal_center_m=self.goal_center.tolist(),source_center_m=self.source_center.tolist(),

                    cube_half_side_m=self.env.cfg.ball_radius_m)



    def step(self,action):

        value=action.detach().cpu().numpy() if hasattr(action,'detach') else self.np.asarray(action)

        if value.shape!=(5,) or not self.np.isfinite(value).all() or self.np.abs(value).max()>1:

            raise ValueError('Exact normalized five-dimensional MPPI action required')

        self.control+=1;self.last_qa=dict(ticks=0,minimum_outer_CAD_gap_m=float('inf'),

              minimum_support_gap_m=float('inf'),original_mesh_crossing_ticks=0,passed=False)

        self.active=True

        try:self.last_diagnostic=self.env.step(value)

        except Exception as error:

            self.last_qa.update(passed=False,error=repr(error));self.trace.flush()

            atomic_json(self.episode_dir/f'private-control-{self.control:03d}-failed.json',self.last_qa)

            raise NativeControlFailure(error,dict(self.last_qa)) from error

        finally:self.active=False

        q=self.last_qa;violation=self.physics_violation(self.last_diagnostic)

        q['passed']=bool(q['ticks']==60 and q['minimum_outer_CAD_gap_m']>=-1e-7

             and q['minimum_support_gap_m']>=-1e-7 and violation is None)

        q['native_reason']=violation;self.trace.flush()

        self.last_diagnostic['independent_mesh_geometry_QA']=dict(q)

        if self.last_phase is None:raise RuntimeError('Missing actual full-rate endpoint audit')

        self.last_diagnostic['tool_minimum_surface_gap_m']=min(self.last_phase['actual_outer_CAD_gap_m'])

        self.last_diagnostic['finger_contact_counts']=[e['count'] for e in self.last_phase['native_contact_samples']]

        forces=self.last_diagnostic['adhesion_audit']['pair_magnitudes_n']

        self.last_diagnostic['finger_adhesion_forces_n']=[forces['left_finger'],forces['right_finger']]

        atomic_json(self.episode_dir/f'private-control-{self.control:03d}.json',self.last_diagnostic)

        return self.adapter.observe(self.env)



    def verify_public_sensor(self,observation):

        np=self.np;o=observation.__dict__;K=o['intrinsic'][0].cpu().numpy();T=o['camera_to_world'][0].cpu().numpy()

        expected=np.asarray([self.sensor['fixed_detail']['intrinsic'],self.sensor['wrist']['intrinsic']])

        intrinsic_error=float(np.abs(K-expected).max())

        fixed=np.asarray(self.sensor['fixed_detail']['reference_camera_to_world'])

        hp=self.env.robot.data.body_pos_w[0,self.env.hand_id].detach().cpu().numpy()/self.env.u

        hq=self.env.robot.data.body_quat_w[0,self.env.hand_id].detach().cpu().numpy()

        Rh=self.rotation(hq);eye=hp+Rh@np.asarray(self.sensor['wrist']['eye_hand_m'])

        R=Rh@np.asarray(self.sensor['wrist']['rotation_hand_from_optical'])

        pos_error=max(float(np.abs(T[0,:3,3]-fixed[:3,3]).max()),float(np.abs(T[1,:3,3]-eye).max()))

        rot_error=max(float(np.abs(T[0,:3,:3]-fixed[:3,:3]).max()),float(np.abs(T[1,:3,:3]-R).max()))

        marker=np.r_[o['support_center_xy_m'][0].cpu().numpy()+np.asarray(self.env.cfg.target_offset_m)[:2]/2,float(o['support_plane_z_m'][0,0])+.15e-6]

        depths=[float((c[:3,:3].T@(marker-c[:3,3]))[2]) for c in T]

        return dict(passed=bool(intrinsic_error<=1e-4 and pos_error<=2e-7 and rot_error<=2e-6 and min(depths)>0),

             declared_marker_positive_depths_m=depths,positive_depth_from_public_calibration=True,

             camera_condition_sha256=self.sensor_contract_sha256,intrinsic_max_abs_px=intrinsic_error,

             mount_position_max_abs_m=pos_error,mount_rotation_max_abs=rot_error,

             robot_telemetry_and_declared_mount_only=True,object_tracking=False)



    def endpoint_row(self):return dict(self.last_diagnostic)

    def last_control_QA(self):return dict(self.last_qa)



    def close(self):

        if self.trace is not None:self.trace.close();self.trace=None

        if self.env is not None:self.env.sim._disable_app_control_on_stop_handle=True

        if self.app is not None:

            try:self.app.app.close()

            finally:self.app=None





def create_bridge(*,plan,output):return NativeBridge(plan=plan,output=output)

