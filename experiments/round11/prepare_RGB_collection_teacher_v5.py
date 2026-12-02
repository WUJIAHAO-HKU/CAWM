"""Allow a nominal ungrasped approach when only the fixed RGB sees the cube."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'rgb_full_task_collection_teacher_v4.py').read_text(encoding='utf-8')
text=text.replace('def observe(self,o,carry=False):','def observe(self,o,carry=False,allow_support_plane_fallback=False):',1)
old="""            self.missing+=1;receipt.update(measured=False,reason=str(error),missing_frames=self.missing)
            if self.position is None or self.missing>12:raise RuntimeError('RGB object unavailable:'+str(error)) from error
            # This is explicitly an estimated carry state, not a fresh image.
            if carry and self.last_command is not None:self.position=self.position+command-self.last_command"""
new="""            self.missing+=1;receipt.update(measured=False,reason=str(error),missing_frames=self.missing)
            fallback=False
            if allow_support_plane_fallback:
                try:
                    component=_saturated_gold_component(images[0])
                    pixel=np.r_[component['center'],1.]
                    ray=T[0,:3,:3]@np.linalg.solve(K[0],pixel)
                    plane=float(o['support_plane_z_m'][0,0])+self.side*.5
                    depth=(plane-T[0,2,3])/ray[2]
                    candidate=T[0,:3,3]+depth*ray
                    if depth>0 and np.isfinite(candidate).all():
                        self.position=candidate;self.missing=0;fallback=True
                        receipt.update(measured=True,source='fixed_RGB_gold_centroid_plus_declared_support_plane',
                            support_plane_assumption=True,valid_only_during_ungrasped_approach=True)
                except (ValueError,RuntimeError,np.linalg.LinAlgError):pass
            if not fallback:
                if self.position is None or self.missing>12:raise RuntimeError('RGB object unavailable:'+str(error)) from error
                # Explicit estimated carry state; never confirms visual lift.
                if carry and self.last_command is not None:self.position=self.position+command-self.last_command"""
assert text.count(old)==1;text=text.replace(old,new,1)
text=text.replace('p,goal,visual=self.geometry.observe(o,carry=carry)',
    "p,goal,visual=self.geometry.observe(o,carry=carry,allow_support_plane_fallback=self.stage in ['approach_above','descend'])",1)
compile(text,'rgb_full_task_collection_teacher_v5.py','exec')
(HERE/'rgb_full_task_collection_teacher_v5.py').write_text(text,encoding='utf-8')
print('Prepared image-only fixed-view approach fallback; lifted/released states still require free stereo evidence.')
