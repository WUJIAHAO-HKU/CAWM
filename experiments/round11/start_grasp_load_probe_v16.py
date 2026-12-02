from transfer_public_targets import connection
from transfer_completed_native import execute
import shlex
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');source=G/'source-v14-0deed8b20a0a'
text=(G/'grasp_repair_v15_fixture_check.py').read_text().replace('GRASP_REPAIR_V15','GRASP_LOAD_V16')
anchor='    for substep in [.002]:'
hook="""    original_velocity=physics._velocity_solve.__func__
    class StopFirst(RuntimeError):pass
    def first_velocity(self,state,dt,attraction):
        answer=original_velocity(self,state,dt,attraction)
        report.setdefault('first_loads',[]).append(dict(
            mode=active_mode,dt_s=dt,contact=val(self.last_contact_audit),
            solution={k:val(v) for k,v in self.last_contact_solution_live.items() if k in ['gap','normal','boundary_v','actual_normal_impulse_Ns','actual_tangent_impulse_world_Ns']},
            offset_m=val(getattr(state,'estimated_finger_gap_bias_m',None)),
            position_m=val(state.object_position_m),q=val(state.finger_joint_position_m),
            command_m=val(state.commanded_aperture_m),tip_spacing_m=val((state.finger_tip_m[:,1]-state.finger_tip_m[:,0]).norm(dim=-1)),
            declared_tip_offset_m=self.cfg.finger_command_tip_offset_m,
            after_velocity=val(answer.object_velocity_m_s)))
        save('first_real_microstep_recorded')
        raise StopFirst()
    physics._velocity_solve=MethodType(first_velocity,physics)
"""
text=text.replace(anchor,hook+anchor)
text=text.replace("            with torch.no_grad():pred=model.imagine(state,saved['actions'][None],mode=mode)",
    "            active_mode=label\n            try:\n                with torch.no_grad():pred=model.imagine(state,saved['actions'][None],mode=mode)\n            except StopFirst:continue")
start=text.index('    bank=torch.stack(');end=text.index("    save('complete')",start)
text=text[:start]+text[end:]
p=G/'grasp_first_load_v16.py';p.write_text(text)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','180',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'grasp-load-v16.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='First actual contact impulse, no complete rejected-control integration')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
