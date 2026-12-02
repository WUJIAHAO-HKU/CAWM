"""Verify gripper response before lifting;52.5um clears a50um cube."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'rgb_full_task_collection_teacher_v2.py').read_text(encoding='utf-8')
old="            if self.elapsed>=10:self.switch('lift')"
new="""            actual=float(o['finger_joint_position_m'][0].sum())
            velocity=float(np.max(np.abs(o['finger_joint_velocity_m_s'][0])))
            # Robot tracking error is permitted telemetry, not a contact label.
            loaded=(actual>opening+.5e-6) and velocity<2e-6
            if (self.elapsed>=12 and loaded) or self.elapsed>=28:self.switch('lift')"""
assert text.count(old)==1;text=text.replace(old,new,1)
old="                if p[2]-self.source[2]>=20e-6:self.switch('transport')"
new="                if visual.get('measured') is True and p[2]-self.source[2]>=20e-6:self.switch('transport')"
assert text.count(old)==1;text=text.replace(old,new,1)
compile(text,'rgb_full_task_collection_teacher_v3.py','exec');(HERE/'rgb_full_task_collection_teacher_v3.py').write_text(text,encoding='utf-8')
print('Prepared actual-joint closure check and image-supported lift progression.')
