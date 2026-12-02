"""Deploy the CAD constraint with the original complete physical executor."""
from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
import prepare_static_inference_package_v66 as prototype

HERE=Path(__file__).resolve().parent
code=prototype.REMOTE.replace('static-clearance-v66','static-clearance-v68')
code=code.replace("['declared_tool_static_clearance_v65.py','deferred_residual_finite_candidate_v57.py']","['declared_tool_static_clearance_v65.py']")
a=code.index("(P/'dynamic_source_recording_v66.py').write_text(")
b=code.index("source=(P/'diagnostic_policy.py')",a)
code=code[:a]+code[b:]
a=code.index("source+='''")
b=code.index("(P/'diagnostic_policy.py').write_text(source)",a)
replacement=r"""source+='''

class DiagnosticPolicy(DiagnosticPolicy):
    # Preserve the original complete physical executor and learned model.
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        spec=json.loads(verify_file(plan['declared_tool_static_constraint']).read_text())
        native=json.loads((Path(plan['runtime']['path'])/'full-condition.json').read_text())
        if native['settings']['declared_config']['contact_offset_m']!=spec['contact_offset_m']:
            raise RuntimeError('Static collision envelope differs from native declared contact offsets')
        from declared_tool_static_clearance_v65 import install as static_constraint
        self._static_tool_constraint=static_constraint(self,
            finger_bounds_m=spec['finger_joint_bounds_m'],contact_offset_m=spec['contact_offset_m'],
            tracking_guard_m=spec['tracking_guard_m'],roundoff_m=spec['roundoff_m'])
'''
"""
code=code[:a]+replacement+code[b:]
code=code.replace("['declared_tool_static_clearance_v65.py','deferred_residual_finite_candidate_v57.py','dynamic_source_recording_v66.py']","['declared_tool_static_clearance_v65.py']")
code=code.replace("numerical_executor_source_sha256=sha(P/'deferred_residual_finite_candidate_v57.py'),","numerical_executor='Original complete frozen executor; no deferred finite-check optimization',")
code=code.replace("deferred_residual_finite_checks=True","physical_numerical_executor_unchanged=True")
anchor="(F/'CPU_TEST_PLAN.json').write_text(json.dumps(plan,indent=2)+'\\n')"
assert code.count(anchor)==1
code=code.replace(anchor,"plan.update(split='development',inference_backend='tensor',episode_seeds=read(Path(plan['fixed10_campaign_contract']['path']))['development_seeds'],repaired_training_provenance=read(trained/'plan.json')['repaired_training_provenance'])\n"+anchor)
code=code.replace("numerical_executor=policy._deferred_residual_finite,","numerical_executor='Original complete physical executor',")
code=code.replace('qawm-common-static-collision-and-exact-inference-v66','qawm-common-static-collision-original-executor-v68')
code=code.replace('qawm-full-model-static-constraint-integration-CPU-v66','qawm-full-model-static-constraint-integration-CPU-v68')
ast.parse(code.replace('SROOT',repr(prototype.S)))


if __name__=='__main__':
    client=connection('219.223.181.7',25118);sftp=client.open_sftp()
    try:
        root=prototype.S+'/static-clearance-v68';mkdir(sftp,root)
        sftp.put(str(HERE/'declared_tool_static_clearance_v65.py'),root+'/declared_tool_static_clearance_v65.py')
        sftp.put(str(HERE/'DECLARED_FINGER_JOINT_BOUNDS_V65.json'),root+'/DECLARED_FINGER_JOINT_BOUNDS.json')
        result=json.loads(execute(client,'python3 -c '+shlex.quote(code.replace('SROOT',repr(prototype.S))),360))
    finally:sftp.close();client.close()
    (HERE/'STATIC_ONLY_PACKAGE_PREPARED_V68.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
