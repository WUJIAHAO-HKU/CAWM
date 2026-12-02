"""Require bilateral loaded jaws; retain actual30nN force-limited physics."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'rgb_full_task_collection_teacher_v3.py').read_text(encoding='utf-8')
text=text.replace('Actual endpoint labels are computed separately after300controls.',
                  'Actual endpoint labels are computed separately after recording.')
text=text.replace('close_aperture_m:float=52.508729e-6','close_aperture_m:float=40e-6')
old="""            actual=float(o['finger_joint_position_m'][0].sum())
            velocity=float(np.max(np.abs(o['finger_joint_velocity_m_s'][0])))
            # Robot tracking error is permitted telemetry, not a contact label.
            loaded=(actual>opening+.5e-6) and velocity<2e-6
            if (self.elapsed>=12 and loaded) or self.elapsed>=28:self.switch('lift')"""
new="""            actual=o['finger_joint_position_m'][0].astype(float)
            velocity=float(np.max(np.abs(o['finger_joint_velocity_m_s'][0])))
            # Both jaws must stall outside their requested targets. A sum
            # tracking error can be caused by just one loaded jaw.
            loaded=bool(np.all(actual>opening*.5+.25e-6) and velocity<2e-6)
            if self.elapsed>=8 and loaded:self.switch('lift')
            elif self.elapsed>=18:
                if self.retries<c.maximum_retries:
                    self.retries+=1;self.source=p.copy();self.switch('approach_above')
                else:self.switch('withdraw_failed')"""
assert text.count(old)==1;text=text.replace(old,new,1)
text=text.replace("target=above;opening=c.close_aperture_m;speed=60e-6", "target=above;opening=c.close_aperture_m;speed=40e-6",1)
text=text.replace("        record=dict(role='RGB_visual_servo_training_collector',", "        record=dict(wall_epoch=__import__('time').time(),actual_finger_positions_m=o['finger_joint_position_m'][0].tolist(),actual_finger_velocities_m_s=o['finger_joint_velocity_m_s'][0].tolist(),commanded_position_m=command.tolist(),role='RGB_visual_servo_training_collector',",1)
compile(text,'rgb_full_task_collection_teacher_v4.py','exec')
(HERE/'rgb_full_task_collection_teacher_v4.py').write_text(text,encoding='utf-8')
print('Prepared bilateral jaw checks,40um requested opening and shorter real lift. Native force remains30nN.')
