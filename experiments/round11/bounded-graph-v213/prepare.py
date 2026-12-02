"""Prepare a separate executor. The existing owner admits only an activated package."""
from pathlib import Path
import hashlib,json,shutil,sys
D=Path(__file__).resolve().parent
S=D.parent
old=S/'package-selective-runtime-v211'
pkg=S/'package-bounded-graph-v213'
parent=S/'jobs/M0-frozen-current-v211-final_test-H10'
job=S/'jobs/M0-frozen-current-v213-final_test-H10'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json' if p.is_dir() else p))
def write(p,x):
 if p.exists():assert read(p)==x,str(p)
 else:p.write_text(json.dumps(x,indent=2))
def relocate(x):
 if isinstance(x,list):return [relocate(v) for v in x]
 if isinstance(x,dict):
  result={k:relocate(v) for k,v in x.items()}
  if 'sha256' in result and str(result.get('path','')).startswith((str(pkg),str(job))):
   result.update(bind(Path(result['path'])))
  return result
 if isinstance(x,str):return x.replace(str(old),str(pkg)).replace(str(parent),str(job))
 return x
def main():
 if (D/'PREPARED.json').exists():return
 assert bind(old)['sha256']=='8ad4a8575d8597864cf6139a97ea5aa55e1c25c0dfd35366c03d7ca99412d5b1'
 assert not pkg.exists() and not job.exists()
 shutil.copytree(old,pkg,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 shutil.copy2(D/'bounded_graph.py',pkg/'bounded_graph.py')
 policy=pkg/'diagnostic_policy.py'
 source=policy.read_text()+"""
_BaseBeforeGraphBudget=DiagnosticPolicy
class DiagnosticPolicy(_BaseBeforeGraphBudget):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        from bounded_graph import install
        self.graph_budget_stats=install(self)
        previous=self.act
        def act(observation):
            action,record=previous(observation)
            record['graph_budget_v213']=dict(self.graph_budget_stats)
            return action,record
        self.act=act
"""
 compile(source,str(policy),'exec')
 policy.write_text(source)
 manifest=read(old/'source-manifest.json')
 manifest['files'].update({'diagnostic_policy.py':sha(policy),'bounded_graph.py':sha(pkg/'bounded_graph.py')})
 manifest['bounded_graph_v213']=dict(parent=bind(old),selective_fine_enabled=True,
  max_captures_per_worker=8,max_per_kernel=2,allowed_batches=[1,16],
  fine_and_repair='eager GPU, same tensor functions',device_headroom_GiB=3,host_headroom_GiB=4)
 (pkg/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
 job.mkdir()
 for name in ['training-receipt.json','checkpoint.pt']:shutil.copy2(parent/name,job/name)
 plan=relocate(read(parent/'plan.json'))
 plan['deployment_id']=job.name
 plan['graph_budget_v213']=manifest['bounded_graph_v213']
 plan['execution_scope']='Independent bounded-graph executor study on the registered32 paired reset seeds, with previous attempts preserved separately'
 write(job/'plan.json',plan)
 sys.path.insert(0,str(pkg))
 from diagnostic_policy import verify_source,diagnostic_execution_receipt
 verify_source(bind(pkg))
 readiness=diagnostic_execution_receipt(plan)
 assert bind(job/'checkpoint.pt')['sha256']=='e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8'
 write(job/'BOUND_CHECKPOINT.json',dict(checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],source=bind(pkg),readiness=readiness))
 write(D/'PREPARED.json',dict(package=bind(pkg),plan=bind(job/'plan.json'),checkpoint=plan['checkpoint']))
if __name__=='__main__':main()
