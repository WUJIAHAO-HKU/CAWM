"""Versioned full-model pilot, preserving the original trainer and optimizer.

The physical position update changes; all neural modules, targets, losses,
sampler, hardware limits and admission thresholds stay fixed.
"""
from pathlib import Path
import hashlib,json,runpy,sys
import torch,integrated_entry
D=Path(__file__).resolve().parent
proof=json.loads((D/'ADMISSION_SUPPORT.json').read_text())
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
if digest(D/'rotational_position.py')!=proof['position_source_sha256']:
 raise RuntimeError('Candidate changed since gradient admission')
if digest(D/'full_support_position.py')!=proof['support_source_sha256']:raise RuntimeError('Full-support candidate changed')
sys.path.insert(0,str(D))
from full_support_position import install
original_prepare=integrated_entry.prepare_integrated_model
original_save=torch.save
receipts=[]
def prepare(model,*args,**kwargs):
 value=original_prepare(model,*args,**kwargs)
 receipt=install(model)
 receipt.update(admitted=True,scope='bounded full-batch H10 training pilot',proof=proof)
 model.integrated_physics_provenance['rigid_position_v181']=receipt
 receipts.append(receipt)
 return value
def save(payload,*args,**kwargs):
 if isinstance(payload,dict) and 'training_protocol' in payload:
  payload=dict(payload,rigid_position_v181=dict(proof=proof,receipts=receipts,
   full_neural_architecture_preserved=True,changed_physical_transition=True,
   registered_success_rate=None))
 return original_save(payload,*args,**kwargs)
integrated_entry.prepare_integrated_model=prepare;torch.save=save
source=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/entry/train_full_joint.py')
sys.path.insert(0,str(source.parent))
runpy.run_path(str(source),run_name='__main__')
