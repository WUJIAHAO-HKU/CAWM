import sys,torch,json
from pathlib import Path
B=Path('/root/blockdata/qawm-contact-task2/opt/qawm-contact');sys.path[:0]=[str(B/'round8/full-joint-neural-release-v10-world-prior'),str(B/'source-v4-kernel5'),str(B/'round5/integrated-release-v6')]
from full_model import restore_full_model
p=B/'round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10-checkpoint.pt';x=torch.load(p,map_location='cpu',weights_only=True)
m=restore_full_model(x,runtime_path=str(B/'round5/integrated-release-v6'),runtime_sha256='71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',device='cpu',backend='tensor')
print('parameters',sum(q.numel() for q in m.parameters()))
for n in ['world_optimizer_steps','perception_repair_updates','formal_complete','formal_precision_target_met','contact_adaptation_complete','training_abort_on_invalid_chain','qualification_promoted','physics_only','world_prior_ready','reward_head_trained']:
 print(n, getattr(m,n,'MISSING'))
print('attrs',[(k,v) for k,v in m.__dict__.items() if 'qual' in k or 'formal' in k or 'accuracy' in k])
