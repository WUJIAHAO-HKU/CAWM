"""Independent gates: successful execution and provenance are separate checks."""
from pathlib import Path
import argparse,gzip,importlib.util,json,sys
import numpy as np
import torch
from runtime import D,LD,sha

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def load(p):
    with gzip.open(p,'rb') as f:return torch.load(f,map_location='cpu',weights_only=False)

def audit():
    gates={};details={}
    for profile,name in [('FP16','utility-first-r1'),('W8A8','utility-int8-r2')]:
        r=read(D/name/'result.json')
        gates[f'{profile}_native_action']=r.get('completed') is True and r.get('kernel_calls',{}).get(profile,0)>0
        details[profile]=dict(path=str(D/name),completed=r.get('completed'),calls=r.get('kernel_calls'))
    selected=read(D/'TASK1_CANONICAL.json') or dict(first='task1-scaled-r1',second='task1-scaled-r2')
    task1=read(D/selected['first']/'result.json')
    gates['task1_native_release_success']=task1.get('endpoint',{}).get('success') is True
    r=read(D/selected['second']/'result.json')
    gates['task1_fresh_process_replay']=r.get('fresh_process_replay',{}).get('position_agreement_0_1um') is True and r.get('fresh_process_replay',{}).get('force_agreement_1e_14N') is True
    gates['allocator_optimizer_resume']=read(D/'ALLOCATOR_RESUME.json').get('passed') is True
    run=D/'task2-learned-r1';result=read(run/'result.json');episode=result.get('endpoint',{})
    gates['task2_complete_grasp_place_release']=episode.get('success') is True
    gates['task2_native_replay']=read(D/'task2-learned-replay-r1/result.json').get('passed') is True
    gates['same_executed_actions']=False;gates['learned_allocation_recomputed']=False
    gates['full_model_modules_executed']=False
    gates['independent_endpoint_success']=False;gates['native_int8_operands_recomputed']=False
    if (D/'utility.pt').exists() and (run/'bindings.json').exists():
        binding=read(run/'bindings.json');sys.path.insert(0,str(LD))
        from learned_allocator import LearnedAllocator
        alloc=LearnedAllocator(D/'utility.pt',qat_sha256=binding['qat']['checkpoint_sha256'])
        assert alloc.sha256==binding['allocator_sha256']
        assert sha(LD/'contact178.pt')==binding['qat']['checkpoint_sha256']
        decisions=[];operands=0
        for path in sorted(run.glob('policy-*.pt.gz')):
            if 'failed' in path.name:continue
            d=load(path);a=d['allocation'];choice,scores=alloc.select(torch.tensor(a['features']),**a['constraints'])
            if choice['id']!=a['selected']['id']:raise RuntimeError('Independent learned allocation mismatch')
            if scores.keys()!=a['scores'].keys() or any(not np.isclose(scores[k],a['scores'][k],rtol=1e-4,atol=1e-6) for k in scores):
                raise RuntimeError('Independent learned utility scores mismatch')
            planned=d['info']['planner']['budget'];assert all(planned[k]==choice[k] for k in ('profile','horizon','candidates','iterations'))
            decisions.append(d)
            mm=d['first_native_int8_mm']
            if mm:
                assert mm['device'].startswith('cuda') and mm['x_dtype']=='torch.int8' and mm['y_dtype']=='torch.int8'
                computed=np.asarray(mm['x'],dtype=np.int64)@np.asarray(mm['y'],dtype=np.int64)
                assert np.array_equal(computed,mm['z']);operands+=1
        gates['learned_allocation_recomputed']=bool(decisions)
        required=('vision.features','vision.project','vision.keypoints','fusion','posterior','graph','imagination','node_prior','edge_prior','event_head','residual_head','residual_load_adapter','reward_head')
        if decisions:
            calls=decisions[-1]['neural_module_calls'];counters=decisions[-1]['counters']
            gates['full_model_modules_executed']=all(calls.get(k,0)>0 for k in required) and all(counters.get(k,0)>0 for k in ('observe_calls','imagine_calls','physical_step_calls'))
            details['full_model_execution']=dict(required_modules=list(required),calls=calls,counters=counters)
        gates['native_int8_operands_recomputed']=operands>0
        actions=episode.get('actions',[]);rows=[]
        if actions:
            for i,action in enumerate(actions,1):
                data=load(run/f'native-{i:03d}.pt.gz');assert np.array_equal(np.asarray(action),data['executed_action'])
                if i<=len(decisions):assert np.array_equal(decisions[i-1]['action'],data['executed_action'])
                rows.append(data['endpoint_row'])
            gates['same_executed_actions']=True
            evaluator=Path(binding['endpoint_evaluator']['path']);assert sha(evaluator)==binding['endpoint_evaluator']['sha256']
            spec=importlib.util.spec_from_file_location('v16_independent_endpoint',evaluator);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
            independent=m.evaluate_cube_episode(rows,protocol=m.CubeEndpointProtocol(**binding['endpoint_protocol']),termination=episode['termination'],**read(run/'endpoint-context.json'))
            details['independent_endpoint']=independent
            gates['independent_endpoint_success']=independent.get('success') is True and episode.get('success') is True
        details['policy_calls']=len(decisions);details['int8_closed_loop_operand_checks']=operands
        details['allocator_distinct_configurations']=sorted({d['allocation']['selected']['id'] for d in decisions})
    # Do not force the learned selector to choose a worse profile just to cover
    # an operator. Matched native policy trials separately exercise W8A8.
    trial_operands=0
    for path in D.glob('utility-*/control-*.pt.gz'):
        d=load(path);mm=d.get('first_native_int8_mm')
        if not mm:continue
        assert mm['device'].startswith('cuda') and mm['x_dtype']=='torch.int8' and mm['y_dtype']=='torch.int8'
        assert np.array_equal(np.asarray(mm['x'],dtype=np.int64)@np.asarray(mm['y'],dtype=np.int64),mm['z'])
        trial_operands+=1
    gates['native_int8_operands_recomputed']=gates['native_int8_operands_recomputed'] or trial_operands>0
    details['int8_native_trial_operand_checks']=trial_operands
    report=dict(schema='qawm-native-generation-chain-v16',all_passed=all(gates.values()),gates=gates,details=details,
      task1=task1.get('endpoint'),task2_outcome=episode.get('outcome'),
      scope='New native synthetic-environment execution chain; no retrospective attribution to authored paper aggregates',
      historical_paper_aggregate_native_binding=False,material_calibrated=False)
    (D/'CHAIN_AUDIT.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
    print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--allow-incomplete',action='store_true');a=parser.parse_args()
    r=audit()
    if not r['all_passed'] and not a.allow_incomplete:sys.exit(1)
