"""Native Diffusion Policy RGB/CNN/UNet, direct HDF5 BaseImageDataset."""
import copy
from pathlib import Path
import h5py,numpy as np,torch
from mini_data import config,stats,finite_action,select_state,validate_file,STATE_INDICES
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.normalize_util import get_range_normalizer_from_stat,get_identity_normalizer_from_stat,get_image_range_normalizer
class MiniDPDataset(BaseImageDataset):
    def __init__(self,split='train'):
        self.split=split;self.names=config()['imitation_splits'][split]
    def __len__(self):return len(self.names)*93
    def get_validation_dataset(self):return MiniDPDataset('validation')
    def __getitem__(self,index):
        e,t=divmod(int(index),93);start=t-1
        with h5py.File(Path(config()['data'])/self.names[e],'r',locking=False) as f:
            metadata=validate_file(f)
            oi=np.maximum([t-1,t],0);rgb=np.stack([f['rgb'][int(i)] for i in oi]);q=np.stack([select_state(f['state'][int(i)],observation_contract=metadata['observation_contract']) for i in oi])
            ai=np.clip(np.arange(start,start+16),0,99);actions=f['action'][:][ai]
        return dict(obs=dict(rgb=torch.from_numpy(rgb.astype(np.float32)/255),qpos=torch.from_numpy(q)),action=torch.from_numpy(actions))
    def get_normalizer(self,**kwargs):
        s=stats();n=LinearNormalizer();convert=lambda d:{k:np.asarray(d[k],np.float32) for k in ['min','max','mean','std']}
        n['qpos']=get_range_normalizer_from_stat(convert(s['state']));n['action']=get_identity_normalizer_from_stat(convert(s['actions']))
        n['rgb']=get_image_range_normalizer();return n
    def get_all_actions(self):
        out=[]
        for name in self.names:
            with h5py.File(Path(config()['data'])/name,'r',locking=False) as f:out.append(f['action'][:])
        return torch.from_numpy(np.concatenate(out))

def make_policy():
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.model.vision.model_getter import get_resnet
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    meta=dict(action=dict(shape=[6]),obs=dict(rgb=dict(shape=[3,96,96],type='rgb'),qpos=dict(shape=[14],type='low_dim')))
    encoder=MultiImageObsEncoder(meta,get_resnet('resnet18',weights=None),crop_shape=(76,76),random_crop=True,use_group_norm=True,imagenet_norm=True)
    p=DiffusionUnetImagePolicy(meta,DDPMScheduler(num_train_timesteps=100,beta_start=.0001,beta_end=.02,beta_schedule='squaredcos_cap_v2',variance_type='fixed_small',clip_sample=True,prediction_type='epsilon'),encoder,horizon=16,n_action_steps=8,n_obs_steps=2,num_inference_steps=100,
        obs_as_global_cond=True,diffusion_step_embed_dim=128,down_dims=[512,1024,2048],kernel_size=5,n_groups=8,cond_predict_scale=True)
    p.set_normalizer(MiniDPDataset().get_normalizer());return p

class Controller:
    def __init__(self,policy):self.policy=policy;self.reset()
    def reset(self):self.previous=None;self.queue=[];self.policy.reset()
    def act(self,rgb,state,*,observation_contract):
        now=(rgb.copy(),select_state(state,observation_contract=observation_contract));prev=self.previous or now;self.previous=now
        if not self.queue:
            device=next(self.policy.parameters()).device
            obs=dict(rgb=torch.as_tensor(np.stack([prev[0],now[0]],axis=1),device=device).float()/255,
                qpos=torch.as_tensor(np.stack([prev[1],now[1]],axis=1),device=device).float())
            with torch.inference_mode():actions=self.policy.predict_action(obs)['action'].cpu().numpy()
            self.queue=[actions[:,i] for i in range(actions.shape[1])]
        return finite_action(self.queue.pop(0),len(rgb))
