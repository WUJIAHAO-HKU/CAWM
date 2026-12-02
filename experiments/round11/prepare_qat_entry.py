"""Freeze QAT's entry point and check actual new dataset bindings on CPU."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
B=Path('/opt/qawm-contact')
R=B/'round11/matched-contact-campaign-v3'
target=R/'QAT/source'
if not target.exists():
    shutil.copytree(B/'round8/fair-full-task-qat-preflight-v2/source',target,
                    ignore=shutil.ignore_patterns('__pycache__'))
    p=target/'train_task_qat.py'
    p.write_text(p.read_text().replace('Train601-604 only; identical calibrated initial checkpoint for all recipes; observers frozen during QAT',
        'Exactly the training groups in the frozen campaign contract; identical calibrated initial checkpoint for all recipes; observers frozen during QAT'))
    p=target/'protocol.py'
    p.write_text(p.read_text().replace('QAT must use exactly formal601-604 train groups; no development/heldout migration',
        'QAT must use exactly the frozen formal training groups; no development/heldout migration'))
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob('*.py')}
    (target/'source-manifest.json').write_text(json.dumps(dict(files=files,
         changes='Provenance wording follows new frozen training cohort; QAT algorithms unchanged'),indent=2))
sys.path[:0]=[str(target),str(R/'source'),str(B/'round5/integrated-release-v6'),str(B/'source-v4-kernel5')]
import torch
torch.set_num_threads(1)
from protocol import verified_source,validate_train_ids,sha
from joint_data import PublicJointEpisodes
from profiles import PROFILES,prepare_switchable
from training import RECIPES,component_plan
ready=json.loads((R/'READY.json').read_text());bindings=ready['bindings']
verified_source(R/'source',ready['source_manifest_sha256'])
verified_source(B/'round5/integrated-release-v6','71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38')
for name,value in bindings.items():
    if sha(value['path'])!=value['sha256']:raise ValueError('Dataset binding changed:'+name)
dataset=PublicJointEpisodes(bindings['dataset']['path'],bindings['dataset']['sha256'],
    bindings['labels']['path'],bindings['labels']['sha256'],bindings['quality']['path'],bindings['quality']['sha256'],
    events=bindings['events']['path'],event_sha=bindings['events']['sha256'],
    reward_sidecar=bindings['rewards']['path'],reward_sha=bindings['rewards']['sha256'])
contract=json.loads((R/'campaign/training_protocol.json').read_text())
validate_train_ids(dataset,contract)
counts={h:len(dataset.windows('train',3,h)) for h in (1,5,10)}
if not all(counts.values()):raise ValueError('Missing unpadded curriculum horizon')
if sha(B/'formal-main-campaign-v1/formal_mppi.py')!='0f00c0b028f300269385655a24db5ce0516df28f1ffe99ad03fe027a28afc683':
    raise ValueError('QAT scorer binding differs')
report=dict(phase='launch_imports_and_actual_data_bindings_passed',device='CPU',
    frozen_training_groups=contract['data']['training'],unpadded_window_counts=counts,
    QAT_profiles=list(PROFILES),paired_recipes=list(RECIPES),
    components=len(component_plan(['ordinary','contact'],PROFILES,4,4)),
    formal_QAT_updates=0,teacher_training_complete_required_before_launch=True,
    neural_architecture_changed=False,physics_constraints_changed=False)
(R/'operations/QAT_LAUNCH_PREFLIGHT.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
