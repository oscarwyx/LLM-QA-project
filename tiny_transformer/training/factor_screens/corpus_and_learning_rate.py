"""Paired corpus / exposure study on Colab; immutable parent, fixed downstream LoRA."""
import argparse,copy,gc,hashlib,json,math,pathlib,random,subprocess,sys,time,types
import numpy as np
import torch
from torch.nn import functional as F

def atomic_json(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def atomic_torch(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');torch.save(x,t);t.replace(p)
def sdpa(self,x):
 b,t,c=x.shape
 q,k,v=[layer(x).view(b,t,self.n_head,self.head_dim).transpose(1,2) for layer in [self.q_proj,self.k_proj,self.v_proj]]
 z=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
 return self.resid_dropout(self.c_proj(z.transpose(1,2).contiguous().view(b,t,c)))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--base',default='/content/tiny_smol_matched_bundle');ap.add_argument('--corpus',default='/content/factor_study/corpus.npz');ap.add_argument('--out',default='/content/pretrain_factors');ap.add_argument('--stages',nargs='+',type=int,default=[2000000,10000000,20000000]);ap.add_argument('--sources',nargs='+',default=['wiki','stories']);ap.add_argument('--seed',type=int,default=261126);ap.add_argument('--smoke',action='store_true');ap.add_argument('--format',choices=['packed','bos_replace','documents'],default='packed');ap.add_argument('--qa-only',action='store_true');ap.add_argument('--train-only',action='store_true');ap.add_argument('--lr',type=float,default=1e-4);ap.add_argument('--qa-seeds',nargs='+',type=int,default=[17101]);a=ap.parse_args()
 assert torch.cuda.is_available();torch.set_num_threads(2)
 sys.path.insert(0,a.base);from tiny_architecture import GPT,GPTConfig
 out=pathlib.Path(a.out);out.mkdir(exist_ok=True,parents=True);base=pathlib.Path(a.base)
 parent=base/'tiny68m.pt';parent_hash=sha(parent);raw=np.load(a.corpus)
 stages=[4096] if a.smoke else sorted(a.stages)
 ck=torch.load(parent,map_location='cpu',weights_only=True)
 protocol={'parent_sha256':parent_hash,'source':vars(a),'stages':stages,'lr':a.lr,'warmup_tokens':200000,'batch':8,'sequence_length':256,'precision':'FP32 master, FP16 autocast and GradScaler','optimizer':'AdamW betas .9,.99, decay .01; clipping 1','lr_schedule':'constant after warmup, independent of stage horizon','comparison':'same parent, optimizer reset, exact processed-token budgets, fixed tokenizer and structure','caveats':['Existing corpus includes parent-exposed text; exposure is not unique new data.','Corpus package includes document/EOS/length properties, not only subject matter.','Single seed screening; confirmation and fresh test required.','Token-matched updates; finite pool repeats after one epoch.']}
 protocol['input_format']=a.format
 protocol['document_format_note']='documents uses the original rows/BOS/boundaries with masked padding; compare as a packing/sampling package, since target order differs from packed.'
 protocol['format_description']='bos_replace replaces only the first input token with BOS; target tokens, window order and budget remain identical to packed. Interior document markers remain. This is a format intervention, not original per-document sampling.'
 if (out/'protocol.json').exists():
  old=json.loads((out/'protocol.json').read_text())
  assert old.get('input_format','packed')==a.format, 'Refuse to mix input formats in an output directory'
  assert old['parent_sha256']==parent_hash
  assert old['lr']==a.lr, 'Refuse to change LR inside an existing trajectory'
  assert old['source']['seed']==a.seed, 'Refuse to resume under a different pretraining seed'
 invocations=out/'protocol_invocations.json'
 history_protocol=json.loads(invocations.read_text()) if invocations.exists() else []
 history_protocol.append(dict(time=time.time(),**protocol))
 atomic_json(invocations,history_protocol)
 atomic_json(out/'protocol.json',protocol)
 if a.qa_only:
  for source in a.sources:
   folder=out/source
   for target in stages:
    path=folder/f'checkpoint_{target}.pt';assert path.exists(),path
    runbase=folder/f'qa_base_{target}';runbase.mkdir(exist_ok=True)
    for name,origin in [('tokenizer.json',base/'tokenizer.json'),('qa_data.json',base/'qa_data.json'),('tiny68m.pt',path)]:
     p=runbase/name
     if not p.exists():p.symlink_to(origin.resolve())
    cmd=[sys.executable,str(base/'run_matched.py'),'--data',str(runbase),'--out',str(folder/f'qa_{target}'),'--models','tiny','--lrs','0.001','--seeds']+[str(seed) for seed in a.qa_seeds]
    if a.smoke:cmd+=['--smoke']
    subprocess.run(cmd,check=True)
  return
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file(str(base/'tokenizer.json'))
 bos=tok.token_to_id('<bos>');assert bos is not None

 for source in a.sources:
  folder=out/source;folder.mkdir(exist_ok=True)
  if (folder/'done.json').exists():
   prior=json.loads((folder/'done.json').read_text())
   checkpoints_complete=all((folder/f'checkpoint_{t}.pt').exists() for t in stages)
   qa_complete=all((folder/f'qa_{t}'/f'tiny_seed{seed}_lr0.001'/'complete.json').exists() for t in stages for seed in a.qa_seeds)
   if prior['tokens']>=max(stages) and checkpoints_complete and (a.train_only or qa_complete):continue
  torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
  m=GPT(GPTConfig(**ck['model_config']));m.load_state_dict(ck['model']);m=m.cuda()
  # Numerically validate the faster attention path before any training.
  m.eval();probe=torch.tensor(raw[source+'_ids'][:64].astype(np.int64),device='cuda')[None]
  with torch.no_grad():ref=m(probe,all_logits=True)[0]
  for b in m.transformer.blocks:b.attn.forward=types.MethodType(sdpa,b.attn)
  with torch.no_grad():fast=m(probe,all_logits=True)[0]
  err=float((ref-fast).abs().max());assert torch.allclose(ref,fast,rtol=2e-4,atol=2e-4),err
  opt=m.configure_optimizer(a.lr,.01);scaler=torch.amp.GradScaler('cuda')
  stream=raw[source+'_ids'];offsets=raw[source+'_offsets'];nwin=len(offsets)-1 if a.format=='documents' else (len(stream)-1)//256
  order=np.random.default_rng(a.seed).permutation(nwin);cursor=epoch=done=step=skipped=0;seen=set();history=[]
  resume=folder/'resume.pt';start=time.time();elapsed=0
  if resume.exists():
   r=torch.load(resume,map_location='cpu',weights_only=False);m.load_state_dict(r['model']);opt.load_state_dict(r['optimizer']);scaler.load_state_dict(r['scaler']);done=r['done'];step=r['step'];cursor=r['cursor'];epoch=r['epoch'];seen=set(r['seen']);history=r['history'];elapsed=r['elapsed'];skipped=r['skipped'];order=np.random.default_rng(a.seed+epoch).permutation(nwin);torch.set_rng_state(r['rng']);torch.cuda.set_rng_state_all(r['cuda_rng']);del r
  @torch.inference_mode()
  def language_eval(label):
   m.eval();results={}
   for split in ['wiki_validation','story_validation']:
    stream_v=raw[split+'_ids'];off=raw[split+'_offsets'];total=count=0
    for j in range(0,min(128,len(off)-1),8):
     rows=[stream_v[off[i]:off[i+1]][:257] for i in range(j,min(j+8,len(off)-1))]
     t=max(len(r)-1 for r in rows);x=torch.zeros((len(rows),t),dtype=torch.long,device='cuda');y=torch.full_like(x,-100)
     for i,row in enumerate(rows):
      z=torch.tensor(row.astype(np.int64),device='cuda');x[i,:len(z)-1]=z[:-1];y[i,:len(z)-1]=z[1:]
     with torch.autocast('cuda',dtype=torch.float16):v=m(x,y)[1]
     n=int((y!=-100).sum());total+=float(v)*n;count+=n
    results[split]={'nll':total/count,'tokens':count}
   atomic_json(folder/f'language_{label}.json',results)
   print('LANGUAGE',source,label,results,flush=True)
  if done==0:language_eval('parent')
  atomic_json(folder/'attention_check.json',{'max_logit_error':err})
  def persist():
   atomic_torch(resume,dict(model=m.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),done=done,step=step,cursor=cursor,epoch=epoch,seen=list(seen),history=history,elapsed=elapsed+time.time()-start,skipped=skipped,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
  for target in stages:
   if target<=done:continue
   while done<target:
    # 8 windows × 256 targets; mask the final partial step to hit an exact budget.
    inds=[]
    for _ in range(8):
     if cursor==nwin:epoch+=1;cursor=0;order=np.random.default_rng(a.seed+epoch).permutation(nwin)
     inds.append(int(order[cursor]));cursor+=1
    if a.format=='documents':
     xa=np.full((8,256),tok.token_to_id('<pad>'),dtype=np.int64);ya=np.full((8,256),-100,dtype=np.int64)
     for j,i in enumerate(inds):
      row=stream[offsets[i]:offsets[i+1]];assert 2<=len(row)<=257 and row[0]==bos
      n=len(row)-1;xa[j,:n]=row[:-1];ya[j,:n]=row[1:]
     valid=np.flatnonzero(ya.reshape(-1)!=-100);nt=min(len(valid),target-done)
     ya.reshape(-1)[valid[nt:]]=-100
     for j,i in enumerate(inds):
      if np.any(ya[j]!=-100):seen.add(i)
     x=torch.from_numpy(xa).cuda();y=torch.from_numpy(ya).cuda()
    else:
     arr=np.stack([stream[i*256:i*256+257] for i in inds]).astype(np.int64)
     x=torch.from_numpy(arr[:,:-1].copy()).cuda();y=torch.from_numpy(arr[:,1:].copy()).cuda();nt=min(2048,target-done);y.view(-1)[nt:]=-100
     if a.format=='bos_replace':x[:,0]=bos
     for i in inds[:math.ceil(nt/256)]:seen.add(i)
    rate=a.lr*min(1.,(done+nt)/200000)
    for g in opt.param_groups:g['lr']=rate
    m.train();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):loss=m(x,y)[1]
    assert torch.isfinite(loss),('nonfinite',source,done)
    oldscale=scaler.get_scale();scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),1.);scaler.step(opt);scaler.update()
    skipped+=int(scaler.get_scale()<oldscale);done+=nt;step+=1
    if step%100==0 or done==target:
     h={'tokens':done,'step':step,'loss':float(loss.detach()),'lr':rate,'seconds':elapsed+time.time()-start,'unique_windows':len(seen),'epoch':epoch,'skipped_updates':skipped};history.append(h);atomic_json(folder/'history.json',history);print(source,h,flush=True)
    if step%500==0:persist()
   path=folder/f'checkpoint_{target}.pt'
   atomic_torch(path,{'model':{k:v.detach().cpu() for k,v in m.state_dict().items()},'model_config':ck['model_config'],'parent_sha256':parent_hash,'additional_tokens':done,'source':source,'seed':a.seed})
   language_eval(target)
   persist();atomic_json(folder/f'checkpoint_{target}.json',{'sha256':sha(path),'tokens':done,'unique_windows':len(seen),'pool_windows':nwin,'epochs':epoch,'seconds':elapsed+time.time()-start})
  del m,opt,scaler;gc.collect();torch.cuda.empty_cache()
  if a.train_only:continue
  # Adapt every saved checkpoint; resume also retries incomplete QA evaluations.
  for target in stages:
   path=folder/f'checkpoint_{target}.pt'
   runbase=folder/f'qa_base_{target}';runbase.mkdir(exist_ok=True)
   for name in ['tokenizer.json','qa_data.json']:
    p=runbase/name
    if not p.exists():p.symlink_to((base/name).resolve())
   p=runbase/'tiny68m.pt'
   if not p.exists():p.symlink_to(path.resolve())
   cmd=[sys.executable,str(base/'run_matched.py'),'--data',str(runbase),'--out',str(folder/f'qa_{target}'),'--models','tiny','--lrs','0.001','--seeds']+[str(seed) for seed in a.qa_seeds]
   if a.smoke:cmd+=['--smoke']
   subprocess.run(cmd,check=True)
  atomic_json(folder/'done.json',{'tokens':done,'parent_unchanged':sha(parent)==parent_hash})
 print('FACTOR_STUDY_COMPLETE',flush=True)
if __name__=='__main__':main()
