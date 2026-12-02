"""Two-rank task/runtime adapter around the unchanged author DP policy and loss.

One global permutation; each window appears once. DDP averages rank gradients,
so local mean loss is scaled by world_size*local_count/global_count. No padding.
"""
import argparse,copy,datetime,hashlib,json,os,random,sys,time
from pathlib import Path
import dill,numpy as np,torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'repo'),str(R/'adapters'),str(R/'scripts')]
from omegaconf import OmegaConf
from diffusion_policy.workspace.train_diffusion_unet_image_workspace import TrainDiffusionUnetImageWorkspace
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.common.pytorch_util import dict_apply,optimizer_to
from dp_cached_data import MiniDPCachedDataset
from native_evidence import state_digest
from checkpoint_window import commit as commit_window, observe as observe_validation
from validation_monitor import evaluate as evaluate_ema

def atomic(path,d):
 path=Path(path);tmp=path.with_name(path.name+'.pending')
 with tmp.open('w') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore(d):
 random.setstate(d['python']);np.random.set_state(d['numpy']);torch.set_rng_state(d['torch']);torch.cuda.set_rng_state(d['cuda'])
def modes(m):return {k:v.training for k,v in m.named_modules()}
def set_modes(m,d):
 for k,v in m.named_modules():v.training=d[k]
def stack(samples):
 x=samples[0]
 return {k:stack([s[k] for s in samples]) for k in x} if isinstance(x,dict) else torch.stack(samples)
class Loss(torch.nn.Module):
 def __init__(self,policy):super().__init__();self.policy=policy
 def forward(self,batch):return self.policy.compute_loss(batch)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--qualification',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--stop',type=int);p.add_argument('--parity-reference');p.add_argument('--controlled',action='store_true');p.add_argument('--single-reference',action='store_true');p.add_argument('--qualification-update-cap',type=int);p.add_argument('--qualification-overfit-test',action='store_true');a=p.parse_args()
 assert a.stop is None or a.qualification, 'Stop override is qualification-only'
 assert not a.qualification_overfit_test or a.qualification, 'Injected monitor test forbidden for full training'
 assert a.qualification_update_cap is None or a.qualification, 'Qualification cap cannot alter full budget'
 rank=int(os.environ.get('LOCAL_RANK','0'));world=1
 torch.set_num_threads(2);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 if world==2:dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=1800))
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 binding=json.loads((R/'binding.json').read_text())
 for f,h in binding['source_files'].items():assert sha(R/f)==h,f
 cfg=OmegaConf.load(R/'config.yaml');cfg.training.resume=False;cfg.training.seed=42
 ws=TrainDiffusionUnetImageWorkspace(cfg,output_dir=str(out))
 dataset=MiniDPCachedDataset();validation=dataset.get_validation_dataset()
 assert len(dataset)==390414 and len(validation)==48825
 updates_per_epoch=(len(dataset)+int(cfg.dataloader.batch_size)-1)//int(cfg.dataloader.batch_size)
 target_updates=int(cfg.training.max_updates)
 assert updates_per_epoch==6101 and target_updates==1000000
 assert int(cfg.training.num_epochs)==(target_updates+updates_per_epoch-1)//updates_per_epoch
 ws.model.set_normalizer(dataset.get_normalizer());ws.ema_model.set_normalizer(dataset.get_normalizer())
 ws.model.to(device);ws.ema_model.to(device)
 ws.lr_scheduler=get_scheduler('cosine',optimizer=ws.optimizer,num_warmup_steps=500,num_training_steps=target_updates,last_epoch=-1)
 ema=EMAModel(ws.ema_model,update_after_step=0,inv_gamma=1.,power=.75,min_value=0.,max_value=.9999)
 train_n=64 if a.controlled else (142 if a.qualification else len(dataset))
 epochs=1 if a.controlled else ((7 if a.qualification_overfit_test else 2) if a.qualification else int(cfg.training.num_epochs))
 run_limit=(a.qualification_update_cap or epochs*((train_n+63)//64)) if a.qualification else target_updates
 assert 0<run_limit<=epochs*((train_n+63)//64)
 runtime=dict(version=2,update_limit=run_limit,binding_sha256=sha(R/'binding.json'),world_size=world,qualification=a.qualification,controlled=a.controlled,epoch=0,cursor=0,updates=0,losses=[],trace=[],counts=dict(train_samples=0,val_samples=0),sampling_batches=None,best_validation=None,ema_monitor=None)
 payload=None
 if a.resume:
  pointer=json.loads((out/'checkpoints/latest.json').read_text());path=out/'checkpoints'/pointer['file'];assert sha(path)==pointer['sha256']
  payload=torch.load(path,map_location='cpu',pickle_module=dill);saved=dill.loads(payload['pickles']['restart_state'])
  assert saved['runtime']['binding_sha256']==runtime['binding_sha256'] and saved['runtime']['world_size']==world
  assert saved['runtime']['qualification']==a.qualification and saved['runtime']['controlled']==a.controlled
  assert saved['runtime']['update_limit']==run_limit
  for name in ['model','ema_model','optimizer','lr_scheduler']:getattr(ws,name).load_state_dict(payload['state_dicts'][name])
  ws.model.to(device);ws.ema_model.to(device);optimizer_to(ws.optimizer,device)
  ema.__dict__.update(saved['ema_runtime']);runtime=saved['runtime']
  set_modes(ws.model,saved['model_modes']);set_modes(ws.ema_model,saved['ema_modes'])
  for name,param in ws.model.named_parameters():
   if saved['gradient_present'][name]:param.grad=torch.zeros_like(param)
  resume_rng=saved['rank_states'][rank]['rng'];del payload
 else:
  assert not (out/'checkpoints/latest.json').exists(),'Refuse old checkpoint without explicit qualification resume'
  assert a.qualification or not (out/'progress.json').exists(),'Refuse existing full run'
 wrapped=Loss(ws.model)
 if world==2:wrapped=DDP(wrapped,device_ids=[rank],output_device=rank,broadcast_buffers=False,find_unused_parameters=True)
 torch.manual_seed(42+rank);torch.cuda.manual_seed(42+rank);np.random.seed(42+rank);random.seed(42+rank)
 if a.resume:restore(resume_rng)
 initial_digest=state_digest(ws.model.state_dict())
 if rank==0:print(json.dumps(dict(event='native_single_gpu_initialized',world_size=world,rank=rank,parameters=sum(p.numel() for p in ws.model.parameters()),initial_model_digest=initial_digest,resumed=a.resume,updates=runtime['updates'],target_updates=target_updates,warmup_updates=500,learning_rate=ws.lr_scheduler.get_last_lr()[0])),flush=True)
 last_save=time.monotonic();started=time.monotonic()
 def gather(obj):
  if world==1:return [obj]
  values=[None]*world;dist.all_gather_object(values,obj);return values
 def progress(phase,**extra):
  if rank==0:atomic(out/'progress.json',dict(phase=phase,epoch=runtime['epoch'],next_batch=runtime['cursor'],updates=runtime['updates'],target_updates=target_updates,world_size=world,global_batch=64,learning_rate=ws.lr_scheduler.get_last_lr()[0],update_limit=run_limit,counts=runtime['counts'],best_validation=runtime['best_validation'],ema_monitor=runtime['ema_monitor'],elapsed_seconds=time.monotonic()-started,**extra))
 def save(reason,selection=None,promote_best=False):
  nonlocal last_save
  torch.cuda.synchronize()
  ranks=gather(dict(rank=rank,rng=rng(),epoch=runtime['epoch'],cursor=runtime['cursor'],data_order_seed=42+runtime['epoch'],data_order_sha256=runtime.get('data_order_sha256')))
  if rank==0:
   ck=out/'checkpoints';ck.mkdir(exist_ok=True)
   import shutil
   assert shutil.disk_usage(ck).free>8*2**30,'Insufficient space for verified full checkpoint commit'
   assert shutil.disk_usage('/home/rae').free>5*2**30,'System disk below required reserve'
   name='restart-step-%09d.ckpt'%runtime['updates'];tmp=ck/(name+'.pending');final=ck/name
   assert not final.exists(),'Committed checkpoint exists'
   ws.global_step=runtime['updates'];ws.epoch=runtime['epoch']
   ws.restart_state=dict(runtime=runtime,rank_states=ranks,ema_runtime={k:v for k,v in vars(ema).items() if k!='averaged_model'},model_modes=modes(ws.model),ema_modes=modes(ws.ema_model),gradient_present={k:v.grad is not None for k,v in ws.model.named_parameters()})
   ws.include_keys=['global_step','epoch','restart_state']
   ws.save_checkpoint(path=tmp,use_thread=False)
   with tmp.open('rb') as f:os.fsync(f.fileno())
   expected={k:state_digest(getattr(ws,k).state_dict()) for k in ['model','ema_model','optimizer','lr_scheduler']}
   check=torch.load(tmp,map_location='cpu',pickle_module=dill)
   assert {k:state_digest(check['state_dicts'][k]) for k in expected}==expected
   assert state_digest(dill.loads(check['pickles']['restart_state']))==state_digest(ws.restart_state)
   del check
   previous=json.loads((ck/'latest.json').read_text())['file'] if (ck/'latest.json').exists() else None
   digest=sha(tmp);os.replace(tmp,final)
   receipt=dict(file=name,sha256=digest,bytes=final.stat().st_size,updates=runtime['updates'],epoch=runtime['epoch'],cursor=runtime['cursor'],state_digests=expected,reason=reason,per_rank_rng=True,world_size=world,previous=previous,verified_before_replacement=True,selection=selection)
   retention=commit_window(ck,receipt,keep=10,promote_best=promote_best)
   print(json.dumps(dict(event='retention_committed',**retention)),flush=True)
   with (out/'checkpoint-history.jsonl').open('a') as f:f.write(json.dumps(receipt)+'\n');f.flush();os.fsync(f.fileno())
   print(json.dumps(dict(event='checkpoint_committed',**receipt)),flush=True)
  if world==2:dist.barrier()
  last_save=time.monotonic()
 def batch(ds,ids):return dict_apply(stack([ds[int(i)] for i in ids]),lambda x:x.to(device,non_blocking=False))
 def weighted(loss,n,total):
  value=loss.detach()*n
  if world==2:dist.all_reduce(value)
  return float(value/total)
 def controlled_loss(b,ids):
  # Qualification only: constant pixels remove crop-location differences;
  # fixed per-example diffusion draws are shared with the native single-GPU reference.
  b['obs']['rgb'].fill_(.5)
  gen=torch.Generator().manual_seed(91042)
  noise=torch.randn((64,16,6),generator=gen)[ids].to(device)
  timestep=torch.randint(0,100,(64,),generator=gen)[ids].to(device)
  orig_randn,orig_randint=torch.randn,torch.randint
  def randn(*args,**kw):
   shape=tuple(args[0]) if len(args)==1 and isinstance(args[0],(tuple,list,torch.Size)) else tuple(args)
   return noise.clone() if shape==tuple(noise.shape) else orig_randn(*args,**kw)
  def randint(*args,**kw):
   shape=tuple(args[2]) if len(args)>=3 else tuple(kw.get('size',()))
   return timestep.clone() if len(args)>=3 and args[0]==0 and args[1]==100 and shape==(len(ids),) else orig_randint(*args,**kw)
  torch.randn,torch.randint=randn,randint
  try:return wrapped(b)
  finally:torch.randn,torch.randint=orig_randn,orig_randint
 if not a.resume:progress('initialized_fresh_native_weights')
 while runtime['epoch']<epochs and runtime['updates']<run_limit:
  epoch=runtime['epoch'];order=torch.randperm(train_n,generator=torch.Generator().manual_seed(42+epoch)).tolist()
  if a.controlled:order=list(range(64))
  order_sha256=hashlib.sha256(np.asarray(order,np.int64).tobytes()).hexdigest()
  if runtime['cursor']:assert runtime['data_order_sha256']==order_sha256,'Restored data order differs'
  runtime['data_order_sha256']=order_sha256
  for cursor in range(runtime['cursor'],(train_n+63)//64):
   global_ids=order[cursor*64:(cursor+1)*64];ids=global_ids[rank::world];assert ids
   b=batch(dataset,ids)
   if runtime['sampling_batches'] is None:
    runtime['sampling_batches']=gather(dict_apply(b,lambda t:t.detach().cpu()))
   ws.model.train();loss=controlled_loss(b,ids) if a.controlled else wrapped(b)
   assert torch.isfinite(loss)
   scaled=loss*(world*len(ids)/len(global_ids));scaled.backward()
   assert all(p.grad is None or torch.isfinite(p.grad).all() for p in ws.model.parameters())
   raw=weighted(loss,len(ids),len(global_ids))
   if a.controlled:
    if rank==0:
     torch.save({k:p.grad.detach().cpu() for k,p in ws.model.named_parameters() if p.grad is not None},out/'controlled-gradients.pt')
   ws.optimizer.step();ws.optimizer.zero_grad();ws.lr_scheduler.step();ema.step(ws.model)
   runtime['updates']+=1;runtime['cursor']=cursor+1;runtime['losses'].append(raw);runtime['counts']['train_samples']+=len(global_ids)
   if a.qualification:runtime['trace'].append(dict(epoch=epoch,cursor=cursor,ids=global_ids,loss=raw,lr=ws.lr_scheduler.get_last_lr()[0]))
   if rank==0 and (runtime['updates']<=3 or runtime['updates']%25==0):print(json.dumps(dict(event='native_progress',updates=runtime['updates'],epoch=epoch,cursor=cursor+1,loss=raw,global_samples=len(global_ids),learning_rate=ws.lr_scheduler.get_last_lr()[0])),flush=True)
   # Save mid-epoch only here. Boundary checkpoints occur after native validation/sampling.
   is_boundary=runtime['cursor']==(train_n+63)//64
   assert runtime['updates']<=run_limit
   if runtime['updates']==run_limit:break
   stopping=a.stop is not None and runtime['updates']>=a.stop
   due=torch.tensor(int(time.monotonic()-last_save>=1800) if rank==0 else 0,device=device)
   if world==2:dist.broadcast(due,src=0)
   if not is_boundary and (bool(due) or stopping):save('qualification_mid_epoch_stop' if stopping else '1800s_interval')
   if stopping and not is_boundary:progress('qualification_stopped');return
   if runtime['updates']%25==0:progress('training',last_loss=raw)
  # Preserve native validation: model loss, EMA sampling, and epoch batch-mean aggregation.
  val_n=57 if a.qualification else len(validation);ds=dataset if a.qualification else validation
  val_losses=[];ws.ema_model.eval()
  with torch.no_grad():
   for start in range(0,val_n,64):
    all_ids=list(range(start,min(start+64,val_n)));ids=all_ids[rank::world];b=batch(ds,ids)
    v=ws.model.compute_loss(b);assert torch.isfinite(v);val_losses.append(weighted(v,len(ids),len(all_ids)))
    runtime['counts']['val_samples']+=len(all_ids)
   if epoch%5==0:
    b=dict_apply(runtime['sampling_batches'][rank],lambda x:x.to(device))
    sample=ws.ema_model.predict_action(b['obs'])['action_pred']
    mse=torch.nn.functional.mse_loss(sample,b['action']);assert torch.isfinite(mse)
  val=float(np.mean(val_losses));train=float(np.mean(runtime['losses']))
  monitor=evaluate_ema(ws.ema_model,ds,batch,qualification=a.qualification)
  if a.qualification_overfit_test:
   monitor['qualification_actual_ema_val_loss']=monitor['ema_val_loss'];monitor['ema_val_loss']=1.0 if epoch==0 else 1.1
   monitor['injected_metric_for_controlflow_test_only']=True
  runtime['ema_monitor'],new_best=observe_validation(runtime['ema_monitor'],monitor['ema_val_loss'],runtime['updates'],tolerance=0.05,patience=5)
  monitor.update(updates=runtime['updates'],epoch_index=epoch,new_best=new_best,**runtime['ema_monitor'])
  if runtime['best_validation'] is None or val<runtime['best_validation']['loss']:runtime['best_validation']=dict(loss=val,epoch=epoch,weights_retained=False,metric='non_ema_native_val_loss_not_selection_metric')
  ws.ema_model.train()
  full_epoch=runtime['cursor']==(train_n+63)//64
  if full_epoch:runtime['epoch']+=1;runtime['cursor']=0
  runtime['losses']=[]
  if rank==0:
   metrics=dict(event='validation',epoch_index=epoch,full_epoch=full_epoch,updates=runtime['updates'],train_loss=train,val_loss=val,learning_rate=ws.lr_scheduler.get_last_lr()[0])
   with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(metrics)+chr(10));f.flush()
   with (out/'ema-validation.jsonl').open('a') as f:f.write(json.dumps(monitor)+chr(10));f.flush()
   print(json.dumps(dict(event='ema_validation',**monitor)),flush=True)
   print(json.dumps(metrics),flush=True)
  progress('training',train_loss=train,val_loss=val)
  stopping=a.stop is not None and runtime['updates']>=a.stop
  complete=runtime['updates']==run_limit
  due=torch.tensor(int(time.monotonic()-last_save>=1800) if rank==0 else 0,device=device)
  if world==2:dist.broadcast(due,src=0)
  overfitting=runtime['ema_monitor']['pause_requested']
  if complete or stopping or bool(due) or new_best or overfitting:
   save('paused_overfitting' if overfitting and not complete else ('complete' if complete else ('best_ema_validation' if new_best else 'epoch_boundary')),selection=monitor,promote_best=new_best)
  if overfitting and not complete:
   progress('paused_overfitting',monitor=monitor,no_automatic_resume=True)
   if rank==0:atomic(out/'report.json',dict(status='paused_overfitting',updates=runtime['updates'],target_updates=target_updates,monitor=monitor,checkpoint_saved=True,no_automatic_resume=True))
   return
  if stopping and not complete:progress('qualification_stopped');return
 assert runtime['updates']==run_limit
 progress('qualification_complete' if a.qualification else 'training_complete_evaluation_held')
 rank_states=gather(dict(rank=rank,rng_digest=state_digest(rng())))
 if rank==0:atomic(out/'report.json',dict(status='passed',update_limit=run_limit,target_updates=target_updates,final_learning_rate=ws.lr_scheduler.get_last_lr()[0],ema_monitor=runtime['ema_monitor'],initial_model_digest=initial_digest,updates=runtime['updates'],epoch=runtime['epoch'],cursor=runtime['cursor'],trace=runtime['trace'],counts=runtime['counts'],rank_states=rank_states,ema_runtime={k:v for k,v in vars(ema).items() if k!='averaged_model'},model_modes=modes(ws.model),ema_modes=modes(ws.ema_model),state_digests={k:state_digest(getattr(ws,k).state_dict()) for k in ['model','ema_model','optimizer','lr_scheduler']}))
 if world==2:dist.destroy_process_group()
if __name__=='__main__':main()
