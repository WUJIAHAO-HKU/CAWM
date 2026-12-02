"""Instance-local inference QP acceleration; the reference engine is untouched."""
import hashlib,inspect,json,types
from pathlib import Path
import torch
import small_position_qp
import rotational_position
import full_support_position


def _solver(reference,source):
    anchor='    for size in range(1,min(constraints,dimension)+1):\n'
    assert source.count(anchor)==1
    text=source.replace(anchor,anchor+'        if bool(torch.isfinite(torch.cat(costs,1)).any(1).all()):break\n')
    namespace=dict(reference.__globals__)
    exec(compile(text,'<instance-local-inference-KKT-v186>','exec'),namespace)
    candidate=namespace[reference.__name__]
    def project(*args,**kwargs):
        return reference(*args,**kwargs) if torch.is_grad_enabled() else candidate(*args,**kwargs)
    return project


def install_for_comparison(physics):
    """Private calibration entry; native installation also verifies its proof."""
    original_source=inspect.getsource(small_position_qp.minimum_metric_projection)
    assert original_source.count('constraints>5 or dimension>4')==1
    ref7=rotational_position.project7
    ref13=full_support_position.full.__globals__['project7']
    fast7=_solver(ref7,original_source.replace('dimension>4','dimension>7'))
    fast13=_solver(ref13,original_source.replace('constraints>5 or dimension>4','constraints>13 or dimension>7'))
    original7=rotational_position.RotationalPosition._project_positions
    original13=full_support_position.full
    def clone(function,solver):
        namespace=dict(function.__globals__,project7=solver)
        copy=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
        copy.__kwdefaults__=function.__kwdefaults__
        return types.MethodType(copy,physics)
    first=clone(original7,fast7);fallback=clone(original13,fast13)
    def project(state):
        old=physics.last_position_audit
        result=first(state)
        if bool((physics._gaps_complete(result)[0]>=-physics.position_specification.geometry_tolerance_m).all()):return result
        physics.last_position_audit=old
        result=fallback(state)
        physics.last_position_audit['all_support_vertices_fallback']=True
        return result
    physics._project_positions=project
    assert rotational_position.project7 is ref7
    assert full_support_position.full.__globals__['project7'] is ref13
    return dict(instance_local=True,reference_module_globals_unchanged=True,
        gradient_enabled_calls_use_reference_QPs=True,physical_tolerances_unchanged=True)


def install(model,reference_physics,proof_path,expected_proof_sha256):
    p=Path(proof_path)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected_proof_sha256
    proof=json.loads(p.read_text())
    assert proof['GPU_cases_passed'] and proof['instance_H10_states_identical']
    assert proof['instance_source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    reference_project=reference_physics._project_positions
    result=install_for_comparison(model.physics)
    assert reference_physics._project_positions is reference_project
    result.update(proof_sha256=expected_proof_sha256,whole_MPPI_agreement_required_before_action=True)
    return result
