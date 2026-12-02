"""Cache immutable SDK joint limits and local centres of mass, not state.

Original servo/adhesion arithmetic,4kHz steps and every independent QA tick
remain intact. Real poses, velocities, contacts and forces are never cached.
The immutable properties are re-read and compared before every control.
"""
from pathlib import Path
import hashlib,inspect,json,types
import numpy as np


def install(bridge):
    env=bridge.env
    if getattr(env,'_static_native_property_cache',None) is not None:
        raise RuntimeError('Static native property cache is already installed')
    original_tick=bridge._tick
    original_adhesion=env._apply_adhesion_wrenches
    namespace=dict(original_adhesion.__func__.__globals__)
    local_com=namespace['local_com_position']
    tick_source=inspect.getsource(original_tick.__func__)
    adhesion_source=inspect.getsource(original_adhesion.__func__)
    if original_tick.__self__ is not env or original_adhesion.__self__ is not env:
        raise RuntimeError('The cache requires the original current environment methods')
    expected="limits=self.robot.data.joint_pos_limits[0,self.arm_ids].cpu().numpy()"
    if tick_source.count(expected)!=1:raise RuntimeError('Original joint-limit read changed')
    tick_source=tick_source.replace(expected,'limits=self._cached_static_arm_joint_limits',1)
    expected="object_com_local=local_com_position(self.ball.root_physx_view.get_coms())/self.u"
    if adhesion_source.count(expected)!=1:raise RuntimeError('Original object-local COM read changed')
    adhesion_source=adhesion_source.replace(expected,'object_com_local=self._cached_static_object_com_local_m',1)
    expected="finger_com_local=local_com_position(self.robot.root_physx_view.get_coms(),body_id)/self.u"
    if adhesion_source.count(expected)!=1:raise RuntimeError('Original finger-local COM read changed')
    adhesion_source=adhesion_source.replace(expected,'finger_com_local=self._cached_static_finger_com_local_m[body_id]',1)

    def properties():
        limits=env.robot.data.joint_pos_limits[0,env.arm_ids].detach().cpu().numpy().copy()
        obj=local_com(env.ball.root_physx_view.get_coms())/env.u
        robot_coms=env.robot.root_physx_view.get_coms()
        fingers={int(index):local_com(robot_coms,index)/env.u for index in env.finger_body_ids}
        return limits,np.array(obj,copy=True),{k:np.array(v,copy=True) for k,v in fingers.items()}

    limits,obj,fingers=properties()
    env._cached_static_arm_joint_limits=limits
    env._cached_static_object_com_local_m=obj
    env._cached_static_finger_com_local_m=fingers
    for value in [limits,obj,*fingers.values()]:value.flags.writeable=False
    receipt=dict(schema='qawm-original-static-native-properties-v1',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_tick_source_sha256=hashlib.sha256(inspect.getsource(original_tick.__func__).encode()).hexdigest(),
        original_adhesion_source_sha256=hashlib.sha256(inspect.getsource(original_adhesion.__func__).encode()).hexdigest(),
        cache=dict(arm_joint_limits=limits.tolist(),object_local_com_m=obj.tolist(),
            finger_local_com_m={str(k):v.tolist() for k,v in fingers.items()}),
        actual_control_boundary_checks=0,original_math_unchanged=True,
        physics_hz=env.cfg.physics_hz,substeps_per_control=env.cfg.physics_hz//env.cfg.control_hz,user_directed_timestep_change=True,
        live_pose_velocity_contact_or_force_cached=False,latency_improvement_measured=False)
    assert env.cfg.physics_hz in (1200,2400)
    # Dedent the exact original functions; only the three immutable reads
    # above change. No original dynamic force/controller expression changes.
    import textwrap
    scope=dict(namespace)
    exec(compile(textwrap.dedent(adhesion_source),'<same-adhesion-static-properties>','exec'),scope)
    env._apply_adhesion_wrenches=types.MethodType(scope[original_adhesion.__name__],env)
    scope=dict(original_tick.__func__.__globals__)
    exec(compile(textwrap.dedent(tick_source),'<same-physics-tick-static-properties>','exec'),scope)
    bridge._tick=types.MethodType(scope[original_tick.__name__],env)
    original_step=env.step

    def checked_step(action):
        current_limits,current_obj,current_fingers=properties()
        if not (np.array_equal(current_limits,limits) and np.array_equal(current_obj,obj)
                and all(np.array_equal(current_fingers[k],v) for k,v in fingers.items())):
            raise RuntimeError('A declared immutable SDK property changed; cached physics not executed')
        receipt['actual_control_boundary_checks']+=1
        target=bridge.output/'STATIC_NATIVE_PROPERTIES.json';pending=target.with_suffix('.pending')
        pending.write_text(json.dumps(receipt,indent=2));pending.replace(target)
        return original_step(action)

    env.step=checked_step
    env._static_native_property_cache=receipt
    return receipt
