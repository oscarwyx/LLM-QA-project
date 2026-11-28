"""SmolLM2-135M architecture/tokenizer-matched pretraining-to-QA control.

Official weights are read-only. Scratch checkpoints and fresh PEFT adapters live
in a separate experiment directory. Historical dev is exploratory, not a test.
"""
import argparse
import array
import collections
import gc
import hashlib
import html
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'output/runtime/qa_hf'),
               str(ROOT/'output/colab/teammate_repo_review_20261126/LLM-generalization/training/src')]
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LlamaConfig
from peft import LoraConfig, TaskType, get_peft_model
from genqa.engine import DEFAULT_TRAINING, score_answer
from qa_prepare_natural_diversity import articles, clean, grams, title_norm

OUT = ROOT/'output/experiments/smol135_control_20261126'
MODEL = ROOT/'output/models/SmolLM2-135M'
ARCH = ROOT/'output/colab/architecture_screen_20261126'
WIKI = ROOT/'output/experiments/wikitext103_natural_20261117'
REV = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
EPOCH_SEEDS = [17,123,2026]

def save(p, x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)

def load(p): return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def event(stage, **kw):
    x=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    save(OUT/'status.json',x);print(json.dumps(x),flush=True)
def sync(device):
    if device=='mps':torch.mps.synchronize()
    elif device=='cuda':torch.cuda.synchronize()
def clear(device):
    gc.collect()
    if device=='mps':torch.mps.empty_cache()
    elif device=='cuda':torch.cuda.empty_cache()
def amp(device):
    enabled=device=='mps' or (device=='cuda' and torch.cuda.is_bf16_supported())
    return torch.autocast(device,dtype=torch.bfloat16,enabled=enabled)
def precision_name(device):
    return 'FP32 weights/moments + BF16 autocast' if device=='mps' or (device=='cuda' and torch.cuda.is_bf16_supported()) else 'FP32 (no autocast)'
def tokenizer():
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    t.pad_token=t.eos_token;t.padding_side='left';return t
def tensor_hash(model, frozen=False):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if frozen and p.requires_grad:continue
        h.update(n.encode());h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'data_ready.json').exists():return
    tok=tokenizer();raw=load(ARCH/'qa_data.json')
    qa={}
    for split in ['train','dev']:
        qa[split]=[]
        for row in raw[split]:
            r={k:row[k] for k in ['qid','title','context','question','answers']}
            r['prompt']=[tok.bos_token_id]+tok.encode('Context: '+r['context']+'\nQuestion: '+r['question']+'\nAnswer:',add_special_tokens=False)
            r['answer']=tok.encode(' '+r['answers'][0],add_special_tokens=False)+[tok.eos_token_id]
            assert len(r['prompt'])+len(r['answer'])<=768
            qa[split].append(r)
    assert len(qa['train'])==2048 and len(qa['dev'])==128
    assert {r['title'] for r in qa['train']}.isdisjoint(r['title'] for r in qa['dev'])
    save(OUT/'qa_data.json',qa)
    source=load(ROOT/'output/experiments/squad_posttraining_data/train-v1.1.json')
    blocked_titles={title_norm(a['title']) for a in source['data']}
    blocked_grams=set()
    for a in source['data']:
        for p in a['paragraphs']:blocked_grams.update(grams(p['context']))
    del source
    valid=list(articles(WIKI/'validation-00000-of-00001.parquet',True))
    blocked_titles.update(title_norm(title) for title,_ in valid)
    texts=[];stats=collections.Counter();seen=set()
    event('prepare_corpus',message='Retokenizing raw WikiText; excluding all SQuAD train articles and exact 13-word overlaps.')
    for i,(title,text) in enumerate(articles(WIKI/'train-00000-of-00002.parquet')):
        if title_norm(title) in blocked_titles:stats['title_excluded']+=1;continue
        text=clean(text);h=hashlib.sha256(text.encode()).hexdigest()
        if h in seen:stats['duplicate_excluded']+=1;continue
        seen.add(h)
        if any(g in blocked_grams for g in grams(text)):stats['13gram_excluded']+=1;continue
        texts.append((title,text,h))
        if i%2000==0:print('FILTER',i,len(texts),flush=True)
    del blocked_grams
    random.Random(261126).shuffle(texts)
    flat=array.array('H');docmeta=[]
    for start in range(0,len(texts),64):
        part=texts[start:start+64]
        encoded=tok([s[1] for s in part],add_special_tokens=False,truncation=False)['input_ids']
        for (title,text,h),ids in zip(part,encoded):
            offset=len(flat);flat.extend(ids);flat.append(tok.eos_token_id)
            docmeta.append(dict(title=title,text_sha256=h,start=offset,end=len(flat)))
        if start%1024==0:print('TOKENIZE',start,len(flat),flush=True)
    np.save(OUT/'wiki_train.npy',np.asarray(flat,dtype=np.uint16));del flat,texts
    # Validation uses disjoint official WikiText validation articles, never QA answers.
    random.Random(261127).shuffle(valid);vf=array.array('H')
    for title,text in valid:
        if title_norm(title) in {title_norm(r['title']) for r in qa['train']+qa['dev']}:continue
        vf.extend(tok.encode(clean(text),add_special_tokens=False));vf.append(tok.eos_token_id)
        if len(vf)>32769:break
    np.save(OUT/'wiki_validation.npy',np.asarray(vf[:32769],dtype=np.uint16))
    save(OUT/'corpus_documents.json',docmeta)
    cfg=load(MODEL/'config.json');save(OUT/'official_config.json',cfg)
    save(OUT/'data_ready.json',dict(qa_sha256=sha(OUT/'qa_data.json'),raw_qa_sha256=sha(ARCH/'qa_data.json'),
        tokenizer_sha256=sha(MODEL/'tokenizer.json'),corpus_sha256=sha(OUT/'wiki_train.npy'),
        validation_sha256=sha(OUT/'wiki_validation.npy'),unique_corpus_tokens=docmeta[-1]['end'],
        train_articles=len(docmeta),qa_train=2048,qa_dev=128,exclusions=dict(stats),
        official_revision=REV,source=load(WIKI/'provenance.json'),
        prompt='BOS + Context: full paragraph / Question: / Answer:',
        max_qa_input_length=max(len(r['prompt'])+len(r['answer']) for r in qa['train']+qa['dev']),
        max_generation=64,context_cropping=False,
        caveats=['Historical development set, repeatedly explored; not an untouched test.',
          'First WikiText training shard only; not a broad web corpus.',
          'Exact13-word exclusion does not eliminate shorter or semantic overlap.',
          'Official pretrained model may have seen this public benchmark.',
          'Corpus repeats after its finite token pool is consumed; report unique vs processed tokens.']))
    event('data_ready',tokens=docmeta[-1]['end'],articles=len(docmeta),qa_train=2048,qa_dev=128)

def build(source,device,seed=261126):
    torch.manual_seed(seed)
    if source=='official':
        model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,
                    dtype=torch.float32,attn_implementation='sdpa')
    else:
        cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True)
        model=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32,attn_implementation='sdpa')
        if source!='random':model.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
    assert sum(p.numel() for p in model.parameters())==134515008
    model.config.use_cache=False
    return model.to(device)

def batch(rows,device,qa=False):
    seq=[r['prompt']+r['answer'] for r in rows] if qa else rows
    width=max(len(s) for s in seq)
    x=torch.zeros((len(seq),width),dtype=torch.long)
    mask=torch.zeros_like(x);y=torch.full_like(x,-100)
    for i,s in enumerate(seq):
        x[i,:len(s)]=torch.as_tensor(s,dtype=torch.long);mask[i,:len(s)]=1
        begin=len(rows[i]['prompt']) if qa else 1
        y[i,begin:len(s)]=x[i,begin:len(s)]
    return x.to(device),mask.to(device),y.to(device)

def sum_loss(model,x,mask,y):
    logits=model(input_ids=x,attention_mask=mask,use_cache=False).logits[:,:-1]
    target=y[:,1:];valid=target!=-100
    return F.cross_entropy(logits[valid].float(),target[valid],reduction='sum')

@torch.inference_mode()
def language(model,device):
    model.eval();stream=np.load(OUT/'wiki_validation.npy');total=nt=0
    for start in range(0,len(stream)-257+1,256*4):
        rr=[stream[j:j+257].tolist() for j in range(start,min(start+256*4,len(stream)-256),256)]
        if not rr:continue
        x,mask,y=batch(rr,device)
        with amp(device):loss=sum_loss(model,x,mask,y)
        total+=float(loss);nt+=sum(len(r)-1 for r in rr)
    return dict(nll=total/nt,target_tokens=nt)

@torch.inference_mode()
def evaluate(model,rows,device,path):
    model.eval();tok=tokenizer();records=[]
    for start in range(0,len(rows),8):
        rr=rows[start:start+8];w=max(len(r['prompt']) for r in rr)
        x=torch.full((len(rr),w),tok.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(x)
        for j,r in enumerate(rr):x[j,-len(r['prompt']):]=torch.tensor(r['prompt'],device=device);mask[j,-len(r['prompt']):]=1
        with amp(device):
            generated=model.generate(input_ids=x,attention_mask=mask,do_sample=False,max_new_tokens=64,
                 use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        for r,g in zip(rr,generated[:,w:].tolist()):
            eos=tok.eos_token_id in g
            if eos:g=g[:g.index(tok.eos_token_id)]
            prediction=tok.decode(g,skip_special_tokens=True);scores=score_answer(prediction,r['answers'])
            records.append(dict(qid=r['qid'],title=r['title'],prediction=prediction,answers=r['answers'],eos=eos,**scores))
    metrics={k:float(np.mean([r[k] for r in records])) for k in ['em','f1']}
    metrics.update(n=len(records),eos_count=sum(r['eos'] for r in records))
    save(path,dict(metrics=metrics,predictions=records));print('QA_EVAL',str(path),json.dumps(metrics),flush=True)
    return metrics

def lora(source,label,seed,device):
    dest=OUT/'qa'/label/f'seed{seed}'
    if (dest/'result.json').exists():return load(dest/'result.json')
    if (dest/'adapter'/'adapter_model.safetensors').exists() and (dest/'history.json').exists():
        from qa_smol135_eval_recovery import recover_evaluation
        return recover_evaluation(source,label,seed,device)
    dest.mkdir(parents=True,exist_ok=True);data=load(OUT/'qa_data.json');hp=DEFAULT_TRAINING
    model=build(source,device)
    if not (OUT/'qa'/label/'base_metrics.json').exists():
        base=dict(language=language(model,device),qa=evaluate(model,data['dev'],device,OUT/'qa'/label/'before_lora_dev.json'))
        save(OUT/'qa'/label/'base_metrics.json',base)
    torch.manual_seed(seed)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=hp['lora_r'],
        lora_alpha=hp['lora_alpha'],lora_dropout=hp['lora_dropout'],target_modules=hp['target_modules'],bias='none'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    params=[p for p in model.parameters() if p.requires_grad]
    frozen=tensor_hash(model,True);ntotal=sum(p.numel() for p in params)
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    steps=hp['epochs']*math.ceil(len(data['train'])/16);warm=math.ceil(hp['warmup_ratio']*steps)
    opt=torch.optim.AdamW(params,lr=hp['learning_rate'],weight_decay=hp['weight_decay'],foreach=False)
    def factor(step):return step/warm if step<warm else .5*(1+math.cos(math.pi*min(1,(step-warm)/(steps-warm))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    config=dict(source=str(source),source_sha256=sha(MODEL/'model.safetensors') if source=='official' else sha(source),
        label=label,seed=seed,team_hparams=hp,device=device,precision=precision_name(device),
        trainable_parameters=ntotal,qa_sha256=sha(OUT/'qa_data.json'),frozen_base_before=frozen,
        loss='answer+EOS token-summed causal CE / all supervised tokens in effective batch',
        differences_from_team=['Plain base-model QA prompt instead of Qwen chat template.',
         'Same local2048/128 article-disjoint SQuAD1.1 subset for all models; not team MRQA split.',
         f'FP32 master weights and {precision_name(device)} on {device}; not the team Qwen weight dtype.'],planned_steps=steps)
    save(dest/'protocol.json',config)
    event('lora',model=label,seed=seed,step=0);start=time.perf_counter();history=[];step=0;targets=0;orderhash=hashlib.sha256()
    for epoch in range(hp['epochs']):
        order=list(range(len(data['train'])));random.Random(seed+epoch).shuffle(order)
        for off in range(0,len(order),16):
            rr=[data['train'][i] for i in order[off:off+16]];nt=sum(len(r['answer']) for r in rr)
            orderhash.update('|'.join(r['qid'] for r in rr).encode())
            model.train();opt.zero_grad(set_to_none=True);ls=0;lr=opt.param_groups[0]['lr']
            for k in range(0,len(rr),4):
                x,mask,y=batch(rr[k:k+4],device,True)
                with amp(device):loss=sum_loss(model,x,mask,y)
                assert torch.isfinite(loss);(loss/nt).backward();ls+=float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();scheduler.step();step+=1;targets+=nt
            if step%32==0 or step==steps:
                h=dict(step=step,loss=ls/nt,lr=lr,seconds=time.perf_counter()-start)
                history.append(h);save(dest/'history.json',history);event('lora',model=label,seed=seed,**h)
    assert frozen==tensor_hash(model,True)
    model.save_pretrained(dest/'adapter');model.gradient_checkpointing_disable()
    # A strict FP32 check must not silently use TF32 matrix multiplication.
    from qa_smol135_eval_recovery import checked_merge
    merged,merge_audit=checked_merge(model,data['dev'][:2],device,dest)
    merge_error=merge_audit['ieee_fp32_max_abs']
    result=dict(dev=evaluate(merged,data['dev'],device,dest/'dev.json'),
        train128=evaluate(merged,data['train'][:128],device,dest/'train128.json'),
        frozen_base_unchanged=True,merge_max_abs=merge_error,merge_validation=merge_audit,seed=seed,model=label,steps=step,
        supervised_tokens=targets,order_sha256=orderhash.hexdigest(),seconds=time.perf_counter()-start)
    save(dest/'result.json',result);report()
    del model,merged,opt,params,loss;clear(device)
    return result

def checkpoint(model,opt,dest,done,step,cursor,history,milestone=True):
    path=dest/(f'tokens_{done}.pt' if milestone else f'recovery_{(step//1250)%2}.pt');tmp=path.with_suffix('.tmp')
    weights={n:p.detach().cpu() for n,p in model.state_dict().items()}
    torch.save(weights,tmp);tmp.replace(path)
    state={'optimizer':opt.state_dict(),'done':done,'step':step,'cursor':cursor,'history':history,
           'torch_rng':torch.get_rng_state(),'checkpoint':str(path),'checkpoint_sha256':sha(path)}
    tmp=dest/'resume.tmp';torch.save(state,tmp);tmp.replace(dest/'resume.pt')
    save(dest/(f'tokens_{done}.json' if milestone else 'recovery.json'),dict(tokens=done,step=step,sha256=state['checkpoint_sha256']))
    return path

def pretrain(device,stages,seed,seeds):
    dest=OUT/f'scratch_seed{seed}';dest.mkdir(exist_ok=True)
    resume=load(OUT/'pretrain_plan.json') if (OUT/'pretrain_plan.json').exists() else None
    plan=dict(seed=seed,stages=stages,optimizer='AdamW',betas=[.9,.95],weight_decay=.1,
       peak_lr=3e-4,warmup_tokens=1_000_000,schedule='linear warmup then constant; checkpoints share a trajectory',
       effective_batch=16,micro_batch=4,targets_per_full_sequence=256,
       precision=precision_name(device),tokenizer_sha256=sha(MODEL/'tokenizer.json'),
       corpus_sha256=sha(OUT/'wiki_train.npy'),qa_seeds=seeds,device=device,
       caveat='One pretraining seed initially. Three downstream seeds cannot establish pretraining-seed robustness.')
    if resume is not None:assert resume==plan,'Pretraining plan is immutable; use a new output directory.'
    save(OUT/'pretrain_plan.json',plan)
    stream=np.load(OUT/'wiki_train.npy',mmap_mode='r');done=step=cursor=0;history=[]
    model=build('random',device,seed)
    groups=[{'params':[p for p in model.parameters() if p.ndim>=2],'weight_decay':.1},
            {'params':[p for p in model.parameters() if p.ndim<2],'weight_decay':0.}]
    opt=torch.optim.AdamW(groups,lr=3e-4,betas=(.9,.95),foreach=False)
    if (dest/'resume.pt').exists():
        state=torch.load(dest/'resume.pt',map_location='cpu',weights_only=False)
        assert sha(state['checkpoint'])==state['checkpoint_sha256']
        model.load_state_dict(torch.load(state['checkpoint'],map_location='cpu',weights_only=True))
        opt.load_state_dict(state['optimizer']);done=state['done'];step=state['step'];cursor=state['cursor'];history=state['history']
        torch.set_rng_state(state['torch_rng']);del state
    else:save(dest/'initial.json',dict(parameter_sha256=tensor_hash(model),language=language(model,device)))
    start=time.perf_counter();start_tokens=done
    for goal in stages:
        if goal<done:continue
        while done<goal:
            rr=[];nt=0
            for _ in range(16):
                take=min(256,goal-done-nt)
                if take<=0:break
                if cursor+take>=len(stream):cursor=0
                rr.append(stream[cursor:cursor+take+1].tolist());cursor+=take;nt+=take
            rate=3e-4*min(1.,(done+nt)/1_000_000)
            for g in opt.param_groups:g['lr']=rate
            opt.zero_grad(set_to_none=True);model.train();ls=0
            for k in range(0,len(rr),4):
                x,mask,y=batch(rr[k:k+4],device)
                with amp(device):loss=sum_loss(model,x,mask,y)
                assert torch.isfinite(loss);(loss/nt).backward();ls+=float(loss.detach())
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            opt.step();done+=nt;step+=1
            if step%50==0 or done==goal:
                sync(device);elapsed=time.perf_counter()-start
                h=dict(tokens=done,step=step,loss=ls/nt,lr=rate,grad_norm=norm,
                   session_seconds=elapsed,session_tokens_per_second=(done-start_tokens)/elapsed,
                   corpus_epochs_approx=done/(len(stream)-1))
                history.append(h);save(dest/'history.json',history);event('pretrain',model='smol135_scratch',**h)
            # Recovery checkpoint every ~5M tokens, in addition to evaluation milestones.
            if step%1250==0 and done!=goal:
                checkpoint(model,opt,dest,done,step,cursor,history,milestone=False)
        ck=checkpoint(model,opt,dest,done,step,cursor,history)
        save(dest/f'language_{done}.json',language(model,device))
        del opt,model,groups;clear(device)
        for s in seeds:lora(str(ck),f'scratch_{done}',s,device)
        model=build(str(ck),device,seed)
        groups=[{'params':[p for p in model.parameters() if p.ndim>=2],'weight_decay':.1},
                {'params':[p for p in model.parameters() if p.ndim<2],'weight_decay':0.}]
        opt=torch.optim.AdamW(groups,lr=3e-4,betas=(.9,.95),foreach=False)
        state=torch.load(dest/'resume.pt',map_location='cpu',weights_only=False)
        opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);del state
        start=time.perf_counter();start_tokens=done
    del model,opt,groups;clear(device)

def verify():
    torch.set_num_threads(4);torch.manual_seed(261126)
    cfg=LlamaConfig(vocab_size=101,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2)
    m=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32,attn_implementation='sdpa').eval()
    rr=[dict(prompt=[0,3,5],answer=[6,7,0]),dict(prompt=[0,3],answer=[8,0])]
    x,mask,y=batch(rr,'cpu',True)
    actual=sum_loss(m,x,mask,y);expected=m(input_ids=x,attention_mask=mask,labels=y,use_cache=False).loss*(y[:,1:]!=-100).sum()
    torch.testing.assert_close(actual,expected)
    logits=m(input_ids=x,attention_mask=mask,use_cache=False).logits.detach()
    xx=x.clone();xx[:,4:]=9
    torch.testing.assert_close(logits[:,:4],m(input_ids=xx,attention_mask=mask,use_cache=False).logits[:,:4])
    pm=get_peft_model(m,LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,lora_dropout=.05,
        target_modules=DEFAULT_TRAINING['target_modules'],bias='none')).eval()
    torch.testing.assert_close(logits,pm(input_ids=x,attention_mask=mask,use_cache=False).logits)
    sum_loss(pm,x,mask,y).backward()
    assert all(p.grad is None for n,p in pm.named_parameters() if 'lora_' not in n)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in pm.named_parameters() if 'lora_B' in n)
    save(OUT/'verification.json',dict(causal_mask=True,shifted_answer_loss_matches_hf=True,
        initial_lora_identity=True,only_adapters_have_gradients=True,torch=torch.__version__))
    print('VERIFY_PASS',flush=True)

def verify_gpu(device):
    data=load(OUT/'qa_data.json');m=build('official',device).eval();rows=data['dev'][:2]
    x,mask,y=batch(rows,device,True)
    with torch.no_grad():
        ours=sum_loss(m,x,mask,y)
        ref=m(input_ids=x,attention_mask=mask,labels=y,use_cache=False).loss*(y[:,1:]!=-100).sum()
    torch.testing.assert_close(ours,ref,atol=.002,rtol=2e-5)
    tok=tokenizer();w=max(len(r['prompt']) for r in rows)
    xx=torch.zeros((2,w),dtype=torch.long,device=device);mm=torch.zeros_like(xx)
    for j,r in enumerate(rows):xx[j,-len(r['prompt']):]=torch.tensor(r['prompt'],device=device);mm[j,-len(r['prompt']):]=1
    with torch.inference_mode():
        gb=m.generate(input_ids=xx,attention_mask=mm,use_cache=True,do_sample=False,max_new_tokens=8,pad_token_id=0,eos_token_id=0)
        singles=[]
        for r in rows:
            one=torch.tensor([r['prompt']],device=device)
            g=m.generate(input_ids=one,attention_mask=torch.ones_like(one),use_cache=False,do_sample=False,max_new_tokens=8,pad_token_id=0,eos_token_id=0)
            singles.append(g[0,len(r['prompt']):].tolist())
    def trim(g):return g[:g.index(0)] if 0 in g else g
    assert [trim(g) for g in gb[:,w:].tolist()]==[trim(g) for g in singles]
    save(OUT/'gpu_verification.json',dict(device=device,parameters=sum(p.numel() for p in m.parameters()),
         vocab=m.config.vocab_size,tied_embeddings=m.lm_head.weight is m.model.embed_tokens.weight,
         actual_model_answer_loss_matches_hf=True,cached_left_padded_batch_matches_uncached_individual=True,
         original_weights_sha256=sha(MODEL/'model.safetensors')))
    print('GPU_VERIFY_PASS',flush=True);del m;clear(device)

def report():
    rows=[]
    for p in sorted((OUT/'qa').glob('*/seed*/result.json')):
        r=load(p);rows.append(dict(model=r['model'],seed=r['seed'],dev_em=r['dev']['em'],dev_f1=r['dev']['f1'],
            train_em=r['train128']['em'],train_f1=r['train128']['f1']))
    save(OUT/'results.json',rows)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]) if not isinstance(r[k],float) else f'{r[k]:.2f}')+'</td>' for k in ['model','seed','dev_em','dev_f1','train_em','train_f1'])+'</tr>' for r in rows)
    status=load(OUT/'status.json') if (OUT/'status.json').exists() else {}
    text='''<!doctype html><meta charset="utf-8"><title>SmolLM2-135M 直接对照</title><style>body{font:17px system-ui;max-width:1050px;margin:45px auto;padding:20px;color:#172439}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}table{border-collapse:collapse;width:100%}small{color:#5b6778}pre{white-space:pre-wrap}</style><h1>SmolLM2-135M：预训练状态 → LoRA QA</h1><p>所有分支使用官方 134,515,008 参数架构、49,152 词表、同一 tokenizer，同一 2048 训练题 / 128 未见文章开发题。同一团队 LoRA：r8、α16、dropout .05、全部7类线性层、2 epochs、LR 2e-4。</p><p>官方权重为参考；自训分支从随机初始化开始。只在完成训练和评估后填入结果，空白不代表零分。</p><table><tr><th>模型</th><th>LoRA seed</th><th>Dev EM</th><th>Dev F1</th><th>Train128 EM</th><th>Train128 F1</th></tr>'''+table+'''</table><h2>解释边界</h2><p>这是重复探索过的短段落 SQuAD 1.1 开发集，不是完整官方 benchmark。三个 LoRA 种子衡量后训练波动；当前只有一个预训练种子，不能据此宣称预训练因素稳定有效。没有触碰保留测试集。</p><p>预训练 token 数是处理量；语料池循环后不等于新增文本量。官方 Base 已经过大规模预训练，可能接触过公开评测材料。</p><h2>最后生成报告时的状态</h2><pre>'''+html.escape(json.dumps(status,indent=2,ensure_ascii=False))+'''</pre><p><a href="results.json">原始结果</a> · <a href="status.json">实时状态 JSON</a> · <a href="data_ready.json">数据协议</a> · <a href="pretrain_plan.json">预训练计划</a></p>'''
    (OUT/'report.html').write_text(text)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','verify','verify_gpu','official','pipeline','report'])
    ap.add_argument('--device',default='mps');ap.add_argument('--seeds',nargs='+',type=int,default=EPOCH_SEEDS)
    ap.add_argument('--stages',nargs='+',type=int,default=[10_000_000,30_000_000,100_000_000]);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    if a.mode=='prepare':prepare();return
    if a.mode=='verify':verify();return
    if a.mode=='verify_gpu':verify_gpu(a.device);return
    if a.mode=='report':report();return
    assert (OUT/'qa_data.json').exists() and (OUT/'verification.json').exists() and (OUT/'gpu_verification.json').exists()
    assert (OUT/'data_ready.json').exists(), 'Wait for corpus and validation preparation to finish.'
    if a.device=='mps':assert torch.backends.mps.is_available()
    if a.device=='cuda':assert torch.cuda.is_available()
    for seed in a.seeds:lora('official','official',seed,a.device)
    if a.mode=='pipeline':
        baseline=[load(OUT/'qa'/'official'/f'seed{s}'/'result.json')['dev']['f1'] for s in a.seeds]
        assert float(np.median(baseline))>=20,'Official positive control failed; investigate QA pipeline before long pretraining.'
        pretrain(a.device,a.stages,261126,a.seeds)
        event('complete',message='Initial matched135M duration study complete; pretraining replication still needed.')
    report()

if __name__=='__main__':
    try:main()
    except Exception as e:
        event('failed',error=repr(e));raise
