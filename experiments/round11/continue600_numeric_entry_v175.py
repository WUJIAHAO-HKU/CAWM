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
def prepare(model,*args,**kwargs):
 value=original_prepare(model,*args,**kwargs)
 receipt=install_for_qualification(model)
 receipt.update(live_training_admitted=True,admission=proof['full_neural_gradient_proof'])
 model.integrated_physics_provenance['qualified_equivalent_tiny_QP_training_execution']=receipt
 receipts.append(receipt)
 return value
def save(payload,*args,**kwargs):
 if isinstance(payload,dict):
  payload=dict(payload,continuation600_v175=dict(protocol_path=str(D/'PROTOCOL.json'),
   protocol_sha256=hashlib.sha256((D/'PROTOCOL.json').read_bytes()).hexdigest(),
   numerical_admission=proof['full_neural_gradient_proof'],model_receipts=receipts,
   budget_extension_does_not_qualify_success=True))
 return original_save(payload,*args,**kwargs)
integrated_entry.prepare_integrated_model=prepare;torch.save=save
source=Path(os.environ['QAWM600_SCIENTIFIC_ENTRY'])
sys.path.insert(0,str(source.parent))
runpy.run_path(str(source),run_name='__main__')
