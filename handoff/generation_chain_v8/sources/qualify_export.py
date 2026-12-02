"""Actual trained QAT scales, complete model restore, CUDA INT8 and recurrent checks."""
import fcntl
import json
import sys
import subprocess
import time
from pathlib import Path
import torch
from prepare import D, S
from qat_export import load_qat, sha
from profiles import precision_phase, ProfileGRUCell

def emit(row):
    print(json.dumps(row), flush=True)
    with (D/'QUALIFICATION.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')

def create_policy():
    plan = json.loads((D/'PLAN.json').read_text())
    sys.path.insert(0, plan['package']['path'])
    from diagnostic_policy import DiagnosticPolicy, verify_source
    verify_source(plan['package'])
    policy = DiagnosticPolicy(plan, device='cuda:0')
    executor, receipt = load_qat(policy, D/'contact178.pt', D/'QAT_BINDING.json')
    policy.belief=None
    policy.planner.reset()
    policy.generator.manual_seed(715)
    return policy, executor, receipt

def main():
    lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
    fcntl.flock(lease,fcntl.LOCK_EX)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise RuntimeError('GPU occupied')
    torch.set_num_threads(1)
    with torch.no_grad():
        policy, executor, receipt = create_policy()
        emit(dict(stage='strict_QAT_restore',receipt=receipt))
        torch.manual_seed(215)
        worst=0.
        tested=0
        with executor.profile('W8A8'), precision_phase(policy.model,'imagination'):
            for name, row in executor.layers.items():
                layer = row['layer']
                for batch in (1,8,16,33):
                    x=torch.randn(batch,layer.in_features,device='cuda')*layer.activation_fake_quant.scale*75
                    actual=layer(x)
                    expected=row['fake_forward'](x)
                    delta=float((actual-expected).abs().max())
                    torch.testing.assert_close(actual,expected,rtol=2e-4,atol=2e-5,msg=lambda text: name+': '+text)
                    worst=max(worst,delta);tested+=1
            # Recurrent unroll tests include both GEMMs and FP32 gates.
            for name, cell in policy.model.named_modules():
                if not isinstance(cell,ProfileGRUCell):continue
                x=torch.randn(3,cell.input_size,device='cuda')*.1
                ha=hb=torch.zeros(3,cell.hidden_size,device='cuda')
                for step in range(10):
                    executor.integer_enabled=True;ha=cell(x,ha)
                    executor.integer_enabled=False;hb=cell(x,hb)
                    torch.testing.assert_close(ha,hb,rtol=2e-3,atol=2e-4)
                executor.integer_enabled=True
                emit(dict(stage='recurrent_equivalence',module=name,steps=10,max_abs=float((ha-hb).abs().max())))
        receipt.update(operator_checks=tested,max_abs_operator_error=worst,operator_export_passed=True,
                       full_physics_rollout_qualified=False)
        (D/'EXPORT_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
        emit(dict(stage='operator_export_passed',checks=tested,max_abs=worst))
        # Compare complete imagined state progression with trained fake quantizers.
        root=S/'jobs/M0-rigid-position-v186-development-H1/seed2026112101'
        model=policy.model
        for i in range(3):
            values=torch.load(root/('public-observation-%03d.pt'%i),weights_only=True,map_location='cpu')
            obs=policy.PublicObservation.from_dict({k:v.cuda() for k,v in values.items()},model.cfg.image_size)
            policy._observability.update(obs)
            policy.belief=model.observe(obs,policy.belief,initial_velocity_is_known_zero=i==0)
        b=policy.belief
        emit(dict(stage='observed',geometry_valid=b.geometry_valid.tolist(),velocity_valid=b.velocity_valid.tolist()))
        actions=torch.zeros((1,3,5),device='cuda')
        results=[]
        for integer in (False,True):
            executor.integer_enabled=integer
            start=time.monotonic()
            with executor.profile('W8A8'):
                pred=model.imagine(b,actions,mode='hybrid')
            results.append(pred)
            emit(dict(stage='complete_rollout',integer=integer,seconds=time.monotonic()-start,
                      finite=bool(torch.isfinite(pred.object_position_m).all()),valid=pred.step_validity.tolist()))
        for name in ('object_position_m','object_velocity_m_s','reward','event_probability'):
            torch.testing.assert_close(getattr(results[0],name),getattr(results[1],name),rtol=1e-3,atol=1e-7 if name.endswith('_m') else 1e-5)
        assert torch.equal(results[0].step_validity,results[1].step_validity)
        receipt['full_physics_rollout_qualified']=True
        (D/'EXPORT_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
        emit(dict(stage='complete',formal_results_eligible=False))

if __name__=='__main__':main()
