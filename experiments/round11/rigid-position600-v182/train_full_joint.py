"""Keep original trainer source, model, optimizer and all admitted physics."""
from pathlib import Path
import hashlib,json,os,runpy,sys
D=Path(__file__).resolve().parent;P=Path('/opt/qawm-contact/round11/qualified-QAT-owner-v112')
proof=json.loads((P/'TRAINING_ADMISSION.json').read_text())
for binding in proof['immutable_files']:
 if hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest()!=binding['sha256']:
  raise RuntimeError('Admitted executor source changed: '+binding['path'])
sys.path.insert(0,str(P))
import integrated_entry,torch
from fused_training_executor_v101 import install_for_qualification
original_prepare=integrated_entry.prepare_integrated_model
original_save=torch.save
receipts=[]
from full_support_position import install as install_position
position_proof=json.loads((D/'ADMISSION_SUPPORT.json').read_text())
for name,key in [('rotational_position.py','position_source_sha256'),('full_support_position.py','support_source_sha256')]:
 if hashlib.sha256((D/name).read_bytes()).hexdigest()!=position_proof[key]:raise RuntimeError('Position solver qualification source changed')
def prepare(model,*args,**kwargs):
 value=original_prepare(model,*args,**kwargs)
 receipt=install_for_qualification(model)
 receipt.update(live_training_admitted=True,admission=proof['full_neural_gradient_proof'])
 model.integrated_physics_provenance['qualified_equivalent_tiny_QP_training_execution']=receipt
 position=install_position(model)
 position.update(admitted=True,admission=position_proof,scope='matched all-variant continuation and inference')
 model.integrated_physics_provenance['rigid_position_v182']=position
 receipt=dict(execution=receipt,position_solver=position)
 receipts.append(receipt)
 return value
def save(payload,*args,**kwargs):
 if isinstance(payload,dict):
  payload=dict(payload,rigid_position600_v182=dict(protocol_path=str(D/'PROTOCOL.json'),
   protocol_sha256=hashlib.sha256((D/'PROTOCOL.json').read_bytes()).hexdigest(),
   numerical_admission=proof['full_neural_gradient_proof'],model_receipts=receipts,
   changed_position_solver=True,neural_architecture_preserved=True,success_rate_requires_frozen_independent_test=True))
 return original_save(payload,*args,**kwargs)
integrated_entry.prepare_integrated_model=prepare;torch.save=save
source=Path(os.environ['QAWM600_SCIENTIFIC_ENTRY'])
sys.path.insert(0,str(source.parent))
runpy.run_path(str(source),run_name='__main__')
