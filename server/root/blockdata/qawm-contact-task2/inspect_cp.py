import torch
p='/root/blockdata/qawm-contact-task2/opt/qawm-contact/round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10-checkpoint.pt'
x=torch.load(p,map_location='cpu',weights_only=False)
print(type(x),list(x.keys()))
for k,v in x.items():
 if k not in ('state_dict','optimizer_state_dict'):
  print(k,repr(v)[:2000])
