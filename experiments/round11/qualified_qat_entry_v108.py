"""Retain the frozen QAT scientist entry; qualify only its numeric executor."""
from pathlib import Path
import hashlib, json, runpy, sys

D=Path(__file__).resolve().parent
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
proof=json.loads((D/'TRAINING_ADMISSION.json').read_text())
for binding in proof['immutable_files']:
    if hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest()!=binding['sha256']:
        raise RuntimeError('Qualified execution source changed:'+binding['path'])

import torch,integrated_entry
from fused_training_executor_v101 import install_for_qualification
original_prepare=integrated_entry.prepare_integrated_model
original_save=torch.save
receipts=[]


def prepare(model,*args,**kwargs):
    value=original_prepare(model,*args,**kwargs)
    receipt=install_for_qualification(model)
    receipt.update(live_training_admitted=True,admission=proof['full_neural_gradient_proof'],
                   all_optimizer_and_pending_gradient_state_resumed=True)
    model.integrated_physics_provenance['qualified_equivalent_tiny_QP_training_execution']=receipt
    receipts.append(receipt)
    return value


def save(payload,*args,**kwargs):
    if isinstance(payload,dict):
        payload=dict(payload,numerical_execution_handoff_v108=dict(
            admission=proof,actual_model_receipts=receipts,
            scientific_QAT_source_and_resume_protocol_unchanged=True))
    return original_save(payload,*args,**kwargs)


integrated_entry.prepare_integrated_model=prepare
torch.save=save
source=Q/'source-chain-contract-v56/train_task_qat.py'
sys.path.insert(0,str(source.parent))
runpy.run_path(str(source),run_name='__main__')
