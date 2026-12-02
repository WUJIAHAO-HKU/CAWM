from transfer_public_targets import connection
from transfer_completed_native import execute
import shlex
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');source=G/'source-v17-contact-limited'
text=(G/'grasp_repair_v17_fixture_check.py').read_text().replace('GRASP_REPAIR_V17','GRASP_REPAIR_V18')
assert text.count('precision=precision(physics),')==1;text=text.replace('precision=precision(physics),','')
anchor='    for substep in [.002]:'
hook="""    original_velocity=physics._velocity_solve.__func__
    trace=[]
    def velocity(self,state,dt,attraction):
        out=original_velocity(self,state,dt,attraction)
        if len(trace)<5 or (not bool(self._valid_during_step.all()) and not any(x.get('first_failure') for x in trace)):
            trace.append(dict(first_failure=not bool(self._valid_during_step.all()),dt_s=dt,
                contact=val(self.last_contact_audit),baseline=val(self.last_pressure_audit),position=val(self.last_position_audit),
                before_position=val(state.object_position_m),after_velocity=val(out.object_velocity_m_s)))
        return out
    physics._velocity_solve=MethodType(velocity,physics)
"""
text=text.replace(anchor,hook+anchor)
text=text.replace("            state=b if belief=='neural' else fitted","            trace=[]\n            state=b if belief=='neural' else fitted")
text=text.replace("            save('case_recorded')","            report['tests'][-1]['first_steps']=trace\n            save('case_recorded')")
p=G/'grasp_repair_v18_fixture_check.py';p.write_text(text)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','600',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'grasp-repair-v18.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Same full repaired physics with original FP32 contact arithmetic and first-failure recording')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
