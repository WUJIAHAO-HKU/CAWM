from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def write(n,x):(D/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def finalize():
    ab=json.loads((D/'ABLATION_BINDINGS.json').read_text());q=json.loads((D/'QAT_EXECUTION_BINDINGS.json').read_text());alloc=json.loads((D/'allocator/EXECUTION_BINDING.json').read_text())
    parent=D.parent/'episode_linkage_v6/MODEL_REGISTRY.json'
    if not parent.exists():parent=D.parent/'episode-linkage-v6-20261106/MODEL_REGISTRY.json'
    registry=json.loads(parent.read_text(encoding='utf8'));rows=[]
    for r in registry:
        label=r['definition']['label'];study=r['definition']['study'];binding=None
        if study=='ablation':binding=next((x for x in ab if label.startswith(x['variant'])),None)
        elif study=='qat' and 'QAT' in label:binding=next(x for x in q if x['recipe']==('ordinary' if 'Ordinary' in label else 'contact'))
        elif study=='allocation' and label=='Learned allocator':binding=alloc
        if binding:rows.append(dict(v6_model_id=r['id'],v6_label=label,fixture_component_binding=binding,relation='new component diagnostic associated with configuration label; not original generator of v6 episodes',native_task_evaluation_binding=None))
    write('V6_COMPONENT_LINKS.json',rows)
    write('PROVENANCE.json',dict(data_origin='synthetic_component_execution',
      ablation='real native variant constructors, numerical fixture updates, strict restoration and neural probes',
      qat='real fake-quant backward and CUDA FP16/INT8 export; saved synthetic operator inputs and outputs',
      allocator='native UtilityRegressor and selection; separately named synthetic-only loader; 384 executed probe trials',
      production_guard_modified=False,old_authored_metrics_rewritten=False,old_v6_execution_provenance_rewritten=False,
      component_link_role='posthoc synthetic component diagnostics, not retrospective causal attribution',
      not_established=['Task2 success rate of these checkpoints','full native CNN/physics/MPC closed-loop execution in v7','formal model/ablation/QAT performance advantage','full-loop deadline and memory benefit']))
    files=[p for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('FILES.json','REMOTE_RECEIPT.json')]
    write('FILES.json',dict(files=[dict(path=p.relative_to(D).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(files)]))
    print('Indexed',len(files),'files',sum(p.stat().st_size for p in files),'bytes')
if __name__=='__main__':finalize()
