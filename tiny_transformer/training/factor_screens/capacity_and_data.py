"""From-scratch 2x2 short pilot: ~5x parameters and exactly 5x distinct documents.

Small nested pools deliberately make data reuse observable within a short budget.
This is NOT the full 64M -> 320M unique-token experiment, nor a trained-base upgrade.
"""
import argparse,ast,copy,gc,hashlib,json,math,pathlib,random,sys,time,types
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,'/tmp/qa_hf_runtime')
from tokenizers import Tokenizer

ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'output/experiments';RUN=OUT/'pretrain_5x_pilot_20261116'
PREVIOUS=OUT/'pretrain_resource_ablation_20261116'
PARENT=OUT/'20261114_235827_story_depth16'
RUN.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['probe','train'],default='probe')
p.add_argument('--arms',nargs='+');args=p.parse_args()
assert torch.backends.mps.is_available()
torch.set_num_threads(4)
SEED=17117
def write(name,data):
    path=RUN/name;tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
src=ROOT/'output/notebooks/tiny_transformer_squad_lora.py'
names={'GPTConfig','GPT','LayerNorm','CausalSelfAttention','MLP','Block'}
exec(compile(ast.Module(body=[n for n in ast.parse(src.read_text()).body
    if isinstance(n,ast.ClassDef) and n.name in names],type_ignores=[]),str(src),'exec'),globals())
def sdpa(self,x):
    b,t,c=x.shape
    q,k,v=[p(x).view(b,t,self.n_head,self.head_dim).transpose(1,2)
           for p in [self.q_proj,self.k_proj,self.v_proj]]
    z=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
    return self.resid_dropout(self.c_proj(z.transpose(1,2).contiguous().view(b,t,c)))
def model(size,device='mps',patched=True):
    torch.manual_seed(SEED)
    m=GPT(GPTConfig(**configs[size]))
    if patched:
        for b in m.transformer.blocks:b.attn.forward=types.MethodType(sdpa,b.attn)
    return m.to(device)
def digest(m):
    h=hashlib.sha256()
    for n,p in m.named_parameters():h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
configs={k:dict(block_size=256,vocab_size=4000,n_layer=l,n_head=h,n_embd=d,dropout=0.,bias=False)
         for k,l,h,d in [('small',16,4,256),('large',21,8,512)]}
tok=Tokenizer.from_file(str(PARENT/'tokenizer.json'))
PAD,BOS,EOS,UNK=[tok.token_to_id(t) for t in ['<pad>','<bos>','<eos>','<unk>']]
cache=torch.load(PREVIOUS/'prepared_data.pt',weights_only=False)
order=list(range(len(cache['new'])));random.Random(SEED).shuffle(order)
large=[cache['new'][i] for i in order[:20480]];small=large[:4096]
pools={'small':small,'large':large};validations=cache['validations']
pairs=json.loads((PREVIOUS/'context_pairs.json').read_text())
assert len(set(r['hash'] for r in large))==20480
assert all(UNK not in r['ids'] and len(r['ids'])<=255 for r in large)
assert {r['hash'] for r in large}.isdisjoint({r['hash'] for vv in validations.values() for r in vv})
budget=sum(len(r['ids'])-1 for r in large)
counts={k:sum(len(r['ids'])-1 for r in pp) for k,pp in pools.items()}
parent_sha=sha(PARENT/'checkpoint_240000107.pt')
manifest=dict(small_hashes=[r['hash'] for r in small],large_hashes=[r['hash'] for r in large],
    small_documents=4096,large_documents=20480,unique_target_token_positions=counts,
    document_ratio=5.,token_ratio=counts['large']/counts['small'],
    validation_hashes={k:[r['hash'] for r in v] for k,v in validations.items()},
    source='Same-source short complete TinyStories documents from previous prepared new-data pool.',
    exact_dedup=True,near_duplicate_audit=False,prepared_cache_sha256=sha(PREVIOUS/'prepared_data.pt'))
write('data_manifest.json',manifest)

def batch(rows,remaining=None):
    x=torch.full((len(rows),256),PAD,dtype=torch.long);y=torch.full_like(x,-100)
    for i,r in enumerate(rows):
        ids=r['ids'];n=len(ids)-1;x[i,:n]=torch.tensor(ids[:-1]);y[i,:n]=torch.tensor(ids[1:])
    if remaining is not None:
        valid=(y!=-100).view(-1).nonzero().flatten();y.view(-1)[valid[remaining:]]=-100
    return x.to('mps'),y.to('mps')
def loss(m,x,y):
    with torch.autocast('mps',dtype=torch.bfloat16):
        logits=m(x,all_logits=True)[0]
        return F.cross_entropy(logits.float().reshape(-1,4000),y.reshape(-1),ignore_index=-100)
@torch.inference_mode()
def nll(m,rows):
    m.eval();total=nt=0;per=[]
    for j in range(0,len(rows),16):
        rr=rows[j:j+16];x,y=batch(rr)
        with torch.autocast('mps',dtype=torch.bfloat16):z=m(x,all_logits=True)[0]
        ls=F.cross_entropy(z.float().transpose(1,2),y,ignore_index=-100,reduction='none')
        sums=ls.sum(1).cpu().tolist();nums=(y!=-100).sum(1).cpu().tolist()
        for r,s,n in zip(rr,sums,nums):per.append(dict(hash=r['hash'],loss_sum=s,tokens=n))
        total+=sum(sums);nt+=sum(nums)
    return dict(nll=total/nt,target_tokens=nt,documents=per)
@torch.inference_mode()
def continuation_lp(m,prompt,answer):
    pi=tok.encode(prompt).ids;ai=tok.encode(answer).ids
    assert tok.encode(prompt+answer).ids==pi+ai
    x=torch.tensor([[BOS]+pi+ai],device='mps')
    with torch.autocast('mps',dtype=torch.bfloat16):z=m(x,all_logits=True)[0][0].float().log_softmax(-1)
    return float(z[torch.arange(len(pi),len(pi)+len(ai),device='mps'),torch.tensor(ai,device='mps')].sum())
@torch.inference_mode()
def generate(m,ids):
    x=torch.tensor([ids],device='mps');generated=[]
    for _ in range(64):
        with torch.autocast('mps',dtype=torch.bfloat16):z=m(x[:,-256:])[0][0,-1].float()
        z[[PAD,BOS,UNK]]=-float('inf');t=int(z.argmax());generated.append(t)
        if t==EOS:break
        x=torch.cat([x,torch.tensor([[t]],device='mps')],dim=1)
    return tok.decode(generated,skip_special_tokens=True)
def evaluate(m,label,tokens,final=False):
    m.eval();start=time.perf_counter()
    result=dict(label=label,tokens=tokens)
    for k,rr in validations.items():result[k]=nll(m,rr)
    result['train_shared128']=nll(m,small[:128])
    result['large_only128']=nll(m,large[4096:4224])
    if final:
        results=[]
        for r in pairs:
            da=continuation_lp(m,r['pa'],r['a'])-continuation_lp(m,r['pa'],r['b'])
            db=continuation_lp(m,r['pb'],r['a'])-continuation_lp(m,r['pb'],r['b'])
            results.append(dict(id=r['id'],da=da,db=db,both_correct=da>0 and db<0))
        result['context_pairs']=results;result['pairs_correct']=sum(v['both_correct'] for v in results)
        result['generations']=[dict(source=k,hash=r['hash'],prompt=tok.decode(r['ids'][1:49]),
            generated=generate(m,r['ids'][:49])) for k,rr in validations.items() for r in rr[:4]]
    result['evaluation_seconds']=time.perf_counter()-start;write(label+'.json',result)
    print('EVAL',label,{k:round(v['nll'],4) for k,v in result.items() if isinstance(v,dict) and 'nll' in v},flush=True)
    return result

if args.mode=='probe':
    result={}
    for size in configs:
        m=model(size,'cpu',patched=False).eval();xx=torch.tensor([[BOS]+tok.encode('Lily carried a red ball.').ids])
        with torch.no_grad():reference=m(xx,all_logits=True)[0]
        for b in m.transformer.blocks:b.attn.forward=types.MethodType(sdpa,b.attn)
        with torch.no_grad():actual=m(xx,all_logits=True)[0]
        torch.testing.assert_close(reference,actual,atol=1e-4,rtol=1e-4)
        m=m.to('mps');x,y=batch(small[:16]);opt=m.configure_optimizer(3e-4,.01)
        with torch.no_grad():fp32=m(x,y)[1];amp=loss(m,x,y)
        error=abs(float(fp32)-float(amp));assert error<.03
        times=[]
        for step in range(9):
            torch.mps.synchronize();t=time.perf_counter();m.train();opt.zero_grad(set_to_none=True)
            l=loss(m,x,y);l.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1.)
            assert torch.isfinite(l) and torch.isfinite(gn);opt.step();torch.mps.synchronize()
            sec=time.perf_counter()-t
            if step>=3:times.append(sec)
        speed=int((y!=-100).sum())*len(times)/sum(times)
        result[size]=dict(parameters=m.num_parameters(),parameter_dtype=str(next(m.parameters()).dtype),
            compute='bfloat16 autocast, float32 cross entropy',target_tokens_per_second=speed,
            mean_step_seconds=sum(times)/len(times),timed_steps=6,amp_loss_absolute_error=error,
            sdpa_matches_reference=True,driver_memory_gb=torch.mps.driver_allocated_memory()/1e9,
            projected_training_seconds_per_arm=budget/speed)
        print('PROBE',size,result[size],flush=True)
        del m,opt,l,x,y,fp32,amp;gc.collect();torch.mps.empty_cache()
    write('speed_probe.json',result)
    print('DATA',counts,'total_seconds_four_arms',2*sum(r['projected_training_seconds_per_arm'] for r in result.values()),flush=True)
    sys.exit(0)

probe=json.loads((RUN/'speed_probe.json').read_text())
spec=dict(configs=configs,parameters={k:v['parameters'] for k,v in probe.items()},
    capacity_ratio=probe['large']['parameters']/probe['small']['parameters'],
    target_tokens_per_arm=budget,seed=SEED,batch_size=16,lr=3e-4,min_lr=3e-5,
    warmup_tokens=100000,weight_decay=.01,betas=[.9,.99],clip_norm=1.,
    precision='float32 parameters/optimizer with bfloat16 autocast and float32 loss',
    initialization='From scratch in ALL arms. Identical initial weights within each model-size contrast.',
    tokenizer_sha256=sha(PARENT/'tokenizer.json'),parent_sha256=parent_sha,
    data=manifest,limitations=['Short early-learning pilot, not fully trained language models or a QA success claim.',
        'Scaled-down pools: 4096 vs 20480 documents, not full 64M vs 320M unique-token corpora.',
        'One seed and one nested subset; fixed LR is not separately tuned for each size.',
        'Same total supervised tokens, different compute and data repetition.',
        'Previously reused development sets; exact dedup only, near-duplicates not audited.',
        'Existing pretrained tokenizer is shared; parent language-model weights are not used.'])
write('protocol.json',spec);(RUN/'experiment_source.py').write_text(pathlib.Path(__file__).read_text())
arms=[(f'{s}_model_{d}_data',s,d) for s in configs for d in pools]
init_hashes={};stream_hashes={}
for name,size,data in arms:
    if args.arms and name not in args.arms:continue
    if (RUN/(name+'_done.json')).exists():continue
    m=model(size);initial=digest(m)
    if size in init_hashes:assert initial==init_hashes[size]
    init_hashes[size]=initial
    opt=m.configure_optimizer(spec['lr'],spec['weight_decay']);rr=pools[data]
    rng=random.Random(SEED+1);order=list(range(len(rr)));rng.shuffle(order);cursor=0
    seen={};done=steps=0;start=time.perf_counter();training_seconds=0.;history=[];trace=hashlib.sha256()
    evaluate(m,name+'_initial',0)
    marks=[250000,1000000,2000000,budget];mark_i=0
    print('START',name,'budget',budget,'params',m.num_parameters(),flush=True)
    while done<budget:
        if cursor==len(order):rng.shuffle(order);cursor=0
        indices=order[cursor:cursor+16];cursor+=len(indices);rows=[rr[i] for i in indices]
        x,y=batch(rows,budget-done);nums=(y!=-100).sum(1).cpu().tolist();count=sum(nums)
        for r,n in zip(rows,nums):
            if n:seen[r['hash']]=max(seen.get(r['hash'],0),n)
            trace.update((r['hash']+':'+str(n)+';').encode())
        lr=spec['min_lr']+.5*(spec['lr']-spec['min_lr'])*(1+math.cos(math.pi*done/budget))
        lr*=min(1.,(done+count)/spec['warmup_tokens'])
        for g in opt.param_groups:g['lr']=lr
        torch.mps.synchronize();t=time.perf_counter();m.train();opt.zero_grad(set_to_none=True)
        l=loss(m,x,y);assert torch.isfinite(l);l.backward();gn=nn.utils.clip_grad_norm_(m.parameters(),1.)
        assert torch.isfinite(gn);opt.step();torch.mps.synchronize();training_seconds+=time.perf_counter()-t
        done+=count;steps+=1
        if steps%100==0 or done==budget:
            row=dict(step=steps,tokens=done,batch_loss=float(l.detach()),lr=lr,
                     training_seconds=training_seconds,wall_seconds=time.perf_counter()-start)
            history.append(row);write(name+'_history.json',history);print('TRAIN',name,row,flush=True)
        if done>=marks[mark_i]:
            evaluate(m,name+('_final' if done==budget else '_at_'+str(marks[mark_i])),done,final=done==budget)
            mark_i+=1
    assert done==budget and len(seen)==len(rr)
    if data=='large':assert sum(seen.values())==budget
    stream=trace.hexdigest()
    if data in stream_hashes:assert stream==stream_hashes[data]
    stream_hashes[data]=stream
    save=RUN/(name+'.pt')
    torch.save(dict(model={k:v.detach().cpu() for k,v in m.state_dict().items()},model_config=configs[size],
                    target_tokens=done,seed=SEED,initialization='scratch'),save)
    state_hash=digest(m)
    del m,opt,l,x,y;gc.collect();torch.mps.empty_cache()
    m=model(size);m.load_state_dict(torch.load(save,map_location='cpu',weights_only=True)['model'])
    assert digest(m)==state_hash
    final=json.loads((RUN/(name+'_final.json')).read_text())
    reload_nll=nll(m,validations['old_source'])['nll']
    assert abs(reload_nll-final['old_source']['nll'])<1e-6
    write(name+'_done.json',dict(name=name,size=size,data=data,parameters=m.num_parameters(),
        steps=steps,target_tokens=done,unique_documents_seen=len(seen),unique_target_positions_seen=sum(seen.values()),
        average_token_repetitions=done/sum(seen.values()),initial_weight_sha256=initial,
        training_stream_sha256=stream,training_seconds=training_seconds,wall_seconds=time.perf_counter()-start,
        checkpoint_reload_verified=True,checkpoint_sha256=sha(save)))
    print('COMPLETE',name,flush=True)
    del m;gc.collect();torch.mps.empty_cache()
assert sha(PARENT/'checkpoint_240000107.pt')==parent_sha
if all((RUN/(n+'_done.json')).exists() for n,_,_ in arms):
    allruns={n:json.loads((RUN/(n+'_done.json')).read_text()) for n,_,_ in arms}
    for size in configs:assert len({r['initial_weight_sha256'] for r in allruns.values() if r['size']==size})==1
    for data in pools:assert len({r['training_stream_sha256'] for r in allruns.values() if r['data']==data})==1
    write('complete.json',dict(runs=4,parent_unchanged=True,matched_initial_weights=True,matched_data_streams=True))
print('REQUESTED_RUNS_FINISHED',flush=True)
