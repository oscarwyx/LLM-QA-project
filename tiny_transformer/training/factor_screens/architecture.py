"""Matched scratch-pretraining architecture screen, with team-recipe PEFT LoRA.

No existing checkpoints are overwritten. This is a small-budget, single-seed
screen, not a replication of Qwen or the team's published benchmark.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'output/colab/tiny_smol_matched/tiny_smol_matched_bundle'
TEAM = ROOT / 'output/colab/teammate_repo_review_20261126/LLM-generalization/training'
STUDY = ROOT / 'output/colab/pretrain_factor_study'
OUT = ROOT / 'output/colab/architecture_screen_20261126'
sys.path[:0] = [str(ROOT / 'output/runtime/qa_hf'), str(BASE), str(TEAM / 'src')]
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer
from tiny_architecture import GPT, GPTConfig
from genqa.engine import score_answer, DEFAULT_TRAINING
from peft import LoraConfig, inject_adapter_in_model


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sync(device):
    if device == 'mps': torch.mps.synchronize()
    if device == 'cuda': torch.cuda.synchronize()


class Attention(nn.Module):
    def __init__(self, original, rope=False):
        super().__init__()
        self.n_head = original.n_head
        self.head_dim = original.head_dim
        self.rope = rope
        for name in ['q_proj', 'k_proj', 'v_proj', 'c_proj', 'attn_dropout', 'resid_dropout']:
            setattr(self, name, getattr(original, name))
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer('inv_freq', inv, persistent=False)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = [p(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
                   for p in [self.q_proj, self.k_proj, self.v_proj]]
        if self.rope:
            freq = torch.outer(torch.arange(t, device=x.device).float(), self.inv_freq)
            angles = torch.cat((freq, freq), dim=-1)[None, None]
            cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
            def rotate(z):
                a, b = z.chunk(2, dim=-1)
                return z * cos + torch.cat((-b, a), dim=-1) * sin
            q, k = rotate(q), rotate(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                   dropout_p=self.attn_dropout.p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.c_proj(y))


class SwiGLU(nn.Module):
    def __init__(self, config, intermediate=1360):
        super().__init__()
        d = config.n_embd
        self.gate_proj = nn.Linear(d, intermediate, bias=False)
        self.up_proj = nn.Linear(d, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, d, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        nn.init.normal_(self.gate_proj.weight, std=1 / math.sqrt(d))
        nn.init.normal_(self.up_proj.weight, std=1 / math.sqrt(d))
        nn.init.normal_(self.down_proj.weight, std=1 / math.sqrt(intermediate * 2 * config.n_layer))

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class VariantGPT(GPT):
    def forward(self, idx, targets=None, all_logits=False):
        b, t = idx.shape
        assert t <= self.config.block_size
        x = self.transformer.wte(idx)
        if self.variant != 'rope':
            x = x + self.transformer.wpe(torch.arange(t, device=idx.device))
        x = self.transformer.drop(x)
        for block in self.transformer.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.training and getattr(self, 'use_checkpoint', False) else block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x if targets is not None or all_logits else x[:, [-1]])
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


def build(variant, seed=261126, config=None):
    config = config or GPTConfig(block_size=256, vocab_size=4000, n_layer=21,
                                n_head=8, n_embd=512, dropout=0., bias=False)
    torch.manual_seed(seed)
    m = VariantGPT(config); m.variant = variant
    for i, block in enumerate(m.transformer.blocks):
        block.attn = Attention(block.attn, rope=variant == 'rope')
        if variant == 'swiglu':
            with torch.random.fork_rng():
                torch.manual_seed(seed + 1000 + i)
                block.mlp = SwiGLU(config, intermediate=round(8 * config.n_embd / 3 / 16) * 16)
    if variant == 'rope': del m.transformer.wpe
    return m


def add_lora(model, seed=17):
    torch.manual_seed(seed)
    hp = DEFAULT_TRAINING
    # Tiny c_proj maps both attention o_proj and MLP down_proj; c_fc maps up_proj.
    targets = ['q_proj', 'k_proj', 'v_proj', 'c_proj', 'c_fc',
               'gate_proj', 'up_proj', 'down_proj']
    cfg = LoraConfig(r=hp['lora_r'], lora_alpha=hp['lora_alpha'],
                    lora_dropout=hp['lora_dropout'], target_modules=targets, bias='none')
    return inject_adapter_in_model(cfg, model)


def verify():
    torch.set_num_threads(4)
    cfg = GPTConfig(block_size=32, vocab_size=101, n_layer=2, n_head=4, n_embd=32, dropout=0.)
    torch.manual_seed(261126); original = GPT(cfg)
    actual = build('baseline', config=cfg)
    x = torch.randint(0, 101, (2, 17)); y = torch.randint(0, 101, (2, 17)); y[:, :5] = -100
    a, la = original(x, y); b, lb = actual(x, y)
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    la.backward(); lb.backward()
    max_grad_diff = 0.
    for (n, p), (n2, p2) in zip(original.named_parameters(), actual.named_parameters()):
        assert n == n2
        torch.testing.assert_close(p.grad, p2.grad, rtol=1e-3, atol=3e-7)
        max_grad_diff = max(max_grad_diff, float((p.grad-p2.grad).abs().max()))
    checks = {'baseline_sdpa_logit_max_abs': float((a-b).detach().abs().max()),
              'baseline_sdpa_gradient_max_abs': max_grad_diff}
    for variant in ['baseline', 'rope', 'swiglu']:
        m = build(variant, config=cfg).eval()
        xx = x.clone(); xx[:, 9:] = (xx[:, 9:] + 10) % 101
        torch.testing.assert_close(m(x,all_logits=True)[0][:,:9], m(xx,all_logits=True)[0][:,:9])
        before = m(x,all_logits=True)[0].detach()
        m = add_lora(m).eval()
        torch.testing.assert_close(before, m(x,all_logits=True)[0])
        loss = m(x,y)[1]; loss.backward()
        assert all(p.grad is None for n,p in m.named_parameters() if 'lora_' not in n)
        assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if 'lora_B' in n)
        checks[variant] = {'causal_mask_pass': True, 'fresh_peft_lora_identity_pass':True,
                           'only_lora_has_gradients':True}
    save(OUT/'verification.json', checks); print(json.dumps(checks), flush=True)


def benchmark(device):
    torch.set_num_threads(4)
    result = []
    for variant in ['baseline','rope','swiglu']:
        m = build(variant).to(device).train()
        opt = m.configure_optimizer(3e-4, .1, betas=(.9,.95))
        x = torch.randint(0,4000,(4,256),device=device)
        times=[]
        for step in range(4):
            sync(device); start=time.perf_counter()
            opt.zero_grad(set_to_none=True); loss=m(x,x)[1]; loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sync(device)
            times.append(time.perf_counter()-start)
        r={'variant':variant,'parameters':sum(p.numel() for p in m.parameters()),
           'device':device,'batch':4,'sequence':256,'seconds_per_step':times,
           'tokens_per_second':1024/float(np.mean(times[1:]))}
        result.append(r);print(json.dumps(r),flush=True)
        del m,opt,loss,x;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    save(OUT/'benchmark.json',result)


def prepare():
    tok = Tokenizer.from_file(str(BASE/'tokenizer.json'))
    old = json.loads((BASE/'qa_data.json').read_text())
    titles = {r['title'] for r in old['train']}
    dev_titles = {r['title'] for r in old['dev']}
    assert titles.isdisjoint(dev_titles)
    source = json.loads((ROOT/'output/experiments/squad_posttraining_data/train-v1.1.json').read_text())
    def pack(row):
        prompt=[1]+tok.encode('Context: '+row['context']+'\nQuestion: '+row['question']+'\nAnswer:').ids
        answer=tok.encode(' '+row['answers'][0]).ids+[2]
        return dict(row,prompt=prompt,answer=answer,budget=min(64,257-len(prompt)))
    old_ids={r['qid'] for r in old['train']}; candidates=[]
    for article in source['data']:
        if article['title'] not in titles:continue
        for paragraph in article['paragraphs']:
            for q in paragraph['qas']:
                if q['id'] in old_ids:continue
                row=pack(dict(qid=q['id'],title=article['title'],context=paragraph['context'],
                    question=q['question'],answers=list(dict.fromkeys(a['text'] for a in q['answers']))))
                if len(row['prompt'])+len(row['answer'])<=257:candidates.append(row)
    random.Random(261126).shuffle(candidates)
    assert len(candidates)>=1728
    tr=[pack(r) for r in old['train']]+candidates[:1728]
    dv=[pack(r) for r in old['dev']]
    assert all(len(r['prompt'])+len(r['answer'])<=257 for r in tr+dv)
    assert {r['qid'] for r in tr}.isdisjoint(r['qid'] for r in dv)
    sealed=json.loads((STUDY/'sealed_test256.json').read_text())
    if isinstance(sealed,dict):
        sealed=next(v for v in sealed.values() if isinstance(v,list) and v and isinstance(v[0],dict) and 'title' in v[0])
    sealed_titles={r['title'] for r in sealed}
    assert titles.isdisjoint(sealed_titles)
    save(OUT/'qa_data.json',{'train':tr,'dev':dv})
    corpus=np.load(STUDY/'corpus.npz')
    rng=np.random.default_rng(261126)
    order=rng.permutation(len(corpus['wiki_offsets'])-1)
    np.save(OUT/'pretrain_order.npy',order)
    manifest={'qa_train':len(tr),'qa_dev':len(dv),'train_articles':len(titles),
              'dev_articles':len(dev_titles),'article_disjoint':True,'sealed_test_scored':False,
              'train_articles_disjoint_from_sealed':True,'qa_sha256':sha(OUT/'qa_data.json'),
              'corpus_sha256':sha(STUDY/'corpus.npz'),'tokenizer_sha256':sha(BASE/'tokenizer.json'),
              'pretrain_order_sha256':sha(OUT/'pretrain_order.npy'),
              'source_sha256':sha(ROOT/'output/experiments/squad_posttraining_data/train-v1.1.json'),
              'differences_from_team':['Same SQuAD1.1 task but our fixed 2048 short-context train / 128 historical dev split.',
               'Native Tiny tokenizer and plain Context/Question/Answer prompt, no Qwen chat template.',
               'All data fit 256 input positions; max length 768 is not exercised.',
               'FP32 MPS instead of CUDA mixed precision. PEFT adapter implementation reused.',
               'c_proj/c_fc names mapped to corresponding attention/MLP linear layers.',
               'No Qwen official or team trained weights loaded; new adapters for each run.']}
    save(OUT/'data_manifest.json',manifest)
    print('PREPARED',json.dumps(manifest),flush=True)


def lm_batch(rows, device):
    t=max(len(s)-1 for s in rows)
    x=torch.zeros((len(rows),t),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,s in enumerate(rows):
        x[i,:len(s)-1]=torch.as_tensor(s[:-1].astype(np.int64))
        y[i,:len(s)-1]=torch.as_tensor(s[1:].astype(np.int64))
    return x.to(device),y.to(device)


def corpus_rows(corpus, prefix, order):
    ids,offsets=corpus[prefix+'_ids'],corpus[prefix+'_offsets']
    return [ids[offsets[i]:offsets[i+1]] for i in order]


@torch.inference_mode()
def lm_eval(model, rows, device):
    model.eval();total=count=0
    for start in range(0,len(rows),4):
        x,y=lm_batch(rows[start:start+4],device);n=int((y!=-100).sum())
        loss=model(x,y)[1];total+=float(loss)*n;count+=n
    return {'nll':total/count,'tokens':count,'rows':len(rows)}


def pretrain(model, variant, budget, device, seed):
    dest=OUT/variant;dest.mkdir(exist_ok=True)
    corpus=np.load(STUDY/'corpus.npz')
    order=np.load(OUT/'pretrain_order.npy')
    rows=corpus_rows(corpus,'wiki',order)
    val=corpus_rows(corpus,'wiki_validation',np.arange(128))
    selected=[];tokens=0
    for row in rows:
        if tokens>=budget:break
        take=min(len(row)-1,budget-tokens)
        if take:selected.append(row[:take+1]);tokens+=take
    assert tokens==budget
    selected_hash=hashlib.sha256(b''.join(s.tobytes() for s in selected)).hexdigest()
    steps=math.ceil(len(selected)/16)
    protocol={'variant':variant,'init_seed':seed,'tokens':tokens,'rows':len(selected),
              'steps':steps,'selected_stream_sha256':selected_hash,'lr':3e-4,
              'warmup_steps':max(1,math.ceil(.1*steps)),'effective_batch':16,'micro_batch':4,
              'betas':[.9,.95],'weight_decay_matrix':.1,'weight_decay_vector':0.,
              'schedule':'10% linear warmup, cosine to 10% LR','dtype':'float32','device':device,
              'parameters':sum(p.numel() for p in model.parameters()),
              'initial_parameter_sha256':parameter_hash(model)}
    save(dest/'pretraining_protocol.json',protocol)
    initial=lm_eval(model,val,device);opt=model.configure_optimizer(3e-4,.1,betas=(.9,.95))
    torch.manual_seed(seed+11);start=time.perf_counter();history=[];done=0
    for step in range(steps):
        group=selected[step*16:(step+1)*16];nt=sum(len(s)-1 for s in group)
        warm=protocol['warmup_steps']
        factor=(step+1)/warm if step<warm else .1+.9*.5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm-1)))
        for pg in opt.param_groups:pg['lr']=3e-4*factor
        model.train();opt.zero_grad(set_to_none=True);loss_sum=0
        for k in range(0,len(group),4):
            rr=group[k:k+4];n=sum(len(s)-1 for s in rr);x,y=lm_batch(rr,device)
            loss=model(x,y)[1];assert torch.isfinite(loss)
            (loss*n/nt).backward();loss_sum+=float(loss.detach())*n
        gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        opt.step();done+=nt
        if (step+1)%25==0 or step+1==steps:
            sync(device);entry={'step':step+1,'tokens':done,'loss':loss_sum/nt,'grad_norm':gn,
                               'seconds':time.perf_counter()-start,'lr':3e-4*factor}
            history.append(entry);save(dest/'pretraining_history.json',history)
            print('PRETRAIN',variant,json.dumps(entry),flush=True)
    final=lm_eval(model,val,device)
    torch.save({'model':{n:t.detach().cpu() for n,t in model.state_dict().items()},
                'variant':variant,'config':vars(model.config),'budget':budget,'seed':seed},dest/'pretrained.pt')
    result={'initial_validation':initial,'final_validation':final,'seconds':time.perf_counter()-start,
            'target_tokens':done,'checkpoint_sha256':sha(dest/'pretrained.pt')}
    save(dest/'pretraining_result.json',result)
    del opt,loss;gc.collect()
    if device=='mps':torch.mps.empty_cache()
    return result


def parameter_hash(model, frozen_only=False):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if frozen_only and p.requires_grad:continue
        h.update(n.encode());h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def qa_batch(rows,device):
    t=max(len(r['prompt'])+len(r['answer'])-1 for r in rows)
    x=torch.zeros((len(rows),t),dtype=torch.long);y=torch.full_like(x,-100)
    for i,r in enumerate(rows):
        s=r['prompt']+r['answer'];x[i,:len(s)-1]=torch.tensor(s[:-1])
        start=len(r['prompt'])-1;y[i,start:start+len(r['answer'])]=torch.tensor(r['answer'])
    return x.to(device),y.to(device)


@torch.inference_mode()
def qa_eval(model,rows,device,path):
    model.eval();tok=Tokenizer.from_file(str(BASE/'tokenizer.json'));records=[]
    for start in range(0,len(rows),8):
        rr=rows[start:start+8];seq=[list(r['prompt']) for r in rr];gens=[[] for _ in rr]
        finished=[False]*len(rr);eos=[False]*len(rr)
        for step in range(max(r['budget'] for r in rr)):
            t=max(len(s) for s in seq);assert t<=256
            x=torch.zeros((len(rr),t),dtype=torch.long,device=device)
            for j,s in enumerate(seq):x[j,:len(s)]=torch.tensor(s,device=device)
            logits=model(x,all_logits=True)[0]
            pred=logits[torch.arange(len(rr),device=device),torch.tensor([len(s)-1 for s in seq],device=device)].argmax(-1).tolist()
            for j,v in enumerate(pred):
                if finished[j]:continue
                if v==2:eos[j]=True;finished[j]=True
                else:
                    gens[j].append(v)
                    if step+1>=rr[j]['budget']:finished[j]=True
                    else:seq[j].append(v)
            if all(finished):break
        for r,g,e in zip(rr,gens,eos):
            text=tok.decode(g,skip_special_tokens=True);score=score_answer(text,r['answers'])
            records.append({'qid':r['qid'],'title':r['title'],'prediction':text,'answers':r['answers'],
                            'em':score['em'],'f1':score['f1'],'eos':e})
    metrics={k:float(np.mean([r[k] for r in records])) for k in ['em','f1']}
    metrics.update(n=len(records),eos_count=sum(r['eos'] for r in records))
    save(path,{'metrics':metrics,'predictions':records});print('EVAL',str(path),json.dumps(metrics),flush=True)
    return metrics


def finetune(model,variant,device):
    dest=OUT/variant;raw=json.loads((OUT/'qa_data.json').read_text());tr,dv=raw['train'],raw['dev']
    if (dest/'adapter.pt').exists():
        return evaluate_saved_adapter(model,variant,device)
    before=qa_eval(model,dv,device,dest/'before_lora_dev.json')
    model=add_lora(model).to(device);model.use_checkpoint=True
    params=[p for p in model.parameters() if p.requires_grad]
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    frozen=parameter_hash(model,True)
    hp=DEFAULT_TRAINING;epochs=hp['epochs'];total_steps=epochs*math.ceil(len(tr)/16)
    warm=math.ceil(hp['warmup_ratio']*total_steps)
    opt=torch.optim.AdamW(params,lr=hp['learning_rate'],weight_decay=hp['weight_decay'])
    def factor(step):
        if step<warm:return step/warm
        return .5*(1+math.cos(math.pi*min(1,max(0,(step-warm)/max(1,total_steps-warm)))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    cfg={'team_hparams':hp,'seed':17,'micro_batch':4,'effective_batch':16,'epochs':epochs,
         'optimizer_betas':[.9,.999],'total_steps':total_steps,'trainable_parameters':sum(p.numel() for p in params),
         'frozen_base_sha256_before':frozen,'precision':'FP32','fresh_adapter':True,
         'loss':'sum answer+EOS CE / targets in effective batch','peft_version':__import__('peft').__version__,
         'target_layers':[n for n,m in model.named_modules() if hasattr(m,'lora_A')]}
    save(dest/'lora_protocol.json',cfg)
    steps=0;history=[];start=time.perf_counter();stream=hashlib.sha256();targets=0
    for epoch in range(epochs):
        order=list(range(len(tr)));random.Random(17+epoch).shuffle(order)
        for offset in range(0,len(order),16):
            group=[tr[i] for i in order[offset:offset+16]];nt=sum(len(r['answer']) for r in group)
            stream.update('|'.join(r['qid'] for r in group).encode());model.train();opt.zero_grad(set_to_none=True);ls=0
            lr=opt.param_groups[0]['lr']
            for k in range(0,len(group),4):
                rr=group[k:k+4];x,y=qa_batch(rr,device);valid=y!=-100
                loss_sum=F.cross_entropy(model(x,all_logits=True)[0][valid],y[valid],reduction='sum')
                assert torch.isfinite(loss_sum);(loss_sum/nt).backward();ls+=float(loss_sum.detach())
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();scheduler.step();steps+=1;targets+=nt
            if steps%25==0 or steps==total_steps:
                entry={'step':steps,'epoch':epoch+1,'loss':ls/nt,'seconds':time.perf_counter()-start,'lr':lr,'target_tokens':targets}
                history.append(entry);save(dest/'lora_history.json',history);print('LORA',variant,json.dumps(entry),flush=True)
    assert parameter_hash(model,True)==frozen
    torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},dest/'adapter.pt')
    merge_for_evaluation(model,dv,device,dest)
    after=qa_eval(model,dv,device,dest/'after_lora_dev.json')
    train=qa_eval(model,tr[:128],device,dest/'after_lora_train128.json')
    result={'before_lora_dev':before,'after_lora_dev':after,'after_lora_train128':train,
            'frozen_base_unchanged':True,'data_order_sha256':stream.hexdigest(),'steps':steps,
            'supervised_tokens':targets,'seconds':time.perf_counter()-start,
            'adapter_parameters':sum(p.numel() for p in params)}
    save(dest/'result.json',result);return result


def merge_for_evaluation(model,rows,device,dest):
    model.eval();x,_=qa_batch(rows[:2],device)
    with torch.inference_mode():before=model(x,all_logits=True)[0].detach().clone()
    layers=[m for m in model.modules() if hasattr(m,'lora_A')]
    for layer in layers:layer.merge(safe_merge=True)
    with torch.inference_mode():after=model(x,all_logits=True)[0]
    torch.testing.assert_close(before,after,rtol=2e-4,atol=3e-4)
    lengths=torch.tensor([len(r['prompt'])-1 for r in rows[:2]],device=device)
    index=torch.arange(2,device=device)
    assert torch.equal(before[index,lengths].argmax(-1),after[index,lengths].argmax(-1))
    save(dest/'merge_evaluation_check.json',{'merged_layers':len(layers),
        'max_logit_absolute_error':float((before-after).abs().max()),
        'two_first_answer_greedy_tokens_identical':True,
        'scope':'Merge applies only to temporary inference model after frozen-base verification. Saved base and adapter are unchanged.'})


def evaluate_saved_adapter(model,variant,device):
    dest=OUT/variant;raw=json.loads((OUT/'qa_data.json').read_text());tr,dv=raw['train'],raw['dev']
    cfg=json.loads((dest/'lora_protocol.json').read_text())
    history=json.loads((dest/'lora_history.json').read_text())
    assert history[-1]['step']==cfg['total_steps']
    model=add_lora(model).to(device)
    state=torch.load(dest/'adapter.pt',map_location='cpu',weights_only=True)
    trainable_names={n for n,p in model.named_parameters() if p.requires_grad}
    assert set(state)==trainable_names
    incompatible=model.load_state_dict(state,strict=False)
    assert not incompatible.unexpected_keys
    assert parameter_hash(model,True)==cfg['frozen_base_sha256_before']
    start=time.perf_counter();merge_for_evaluation(model,dv,device,dest)
    after=qa_eval(model,dv,device,dest/'after_lora_dev.json')
    train=qa_eval(model,tr[:128],device,dest/'after_lora_train128.json')
    stream=hashlib.sha256()
    for epoch in range(cfg['epochs']):
        order=list(range(len(tr)));random.Random(17+epoch).shuffle(order)
        for off in range(0,len(order),16):
            stream.update('|'.join(tr[i]['qid'] for i in order[off:off+16]).encode())
    before=json.loads((dest/'before_lora_dev.json').read_text())['metrics']
    result={'before_lora_dev':before,'after_lora_dev':after,'after_lora_train128':train,
            'frozen_base_unchanged':True,'data_order_sha256':stream.hexdigest(),
            'steps':cfg['total_steps'],'supervised_tokens':history[-1]['target_tokens'],
            'seconds':history[-1]['seconds']+time.perf_counter()-start,
            'adapter_parameters':cfg['trainable_parameters'],'resumed_evaluation_only':True,
            'evaluation_adapter_merged':True}
    save(dest/'result.json',result);return result


def run(device,budget,variants,seed):
    torch.set_num_threads(4)
    assert device!='mps' or torch.backends.mps.is_available()
    if not (OUT/'data_manifest.json').exists():prepare()
    save(OUT/'screen_protocol.json',{'variants':['baseline','rope','swiglu'],'pretrain_target_tokens_each':budget,
         'init_seed':seed,'lora_seed':17,'script_sha256':sha(__file__),'torch':torch.__version__,
         'scope':'Exploratory scratch-pretraining architecture screen; one initialization seed, historical dev only.',
         'rope_theta':10000,'swiglu_intermediate':1360,'model':'21 layers, width512, heads8, vocab4000, context256',
         'limitations':['Short budget may leave QA at a floor; does not test converged architecture quality.',
          'LoRA rank matches but SwiGLU has a different adapter parameter count; attribution needs follow-up.',
          'Same token budget does not mean identical walltime/FLOPs.',
          'Same initializer families and common tensor values; different nonlinearities imply different initial activation statistics.',
          'Our fixed short-context data and tokenizer differ from team Qwen benchmark.']})
    for variant in variants:
        dest=OUT/variant
        if (dest/'result.json').exists():continue
        model=build(variant,seed).to(device)
        if (dest/'pretrained.pt').exists():
            ck=torch.load(dest/'pretrained.pt',map_location='cpu',weights_only=True)
            assert ck['budget']==budget and ck['seed']==seed
            model.load_state_dict(ck['model'],strict=True);del ck
        else:pretrain(model,variant,budget,device,seed)
        finetune(model,variant,device)
        del model;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    print('SCREEN_COMPLETE',str(OUT),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['verify','benchmark','prepare','run'])
    ap.add_argument('--device',default='mps');ap.add_argument('--tokens',type=int,default=2000000)
    ap.add_argument('--variants',nargs='+',default=['baseline','rope','swiglu']);ap.add_argument('--seed',type=int,default=261126);a=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.command=='verify':verify()
    if a.command=='benchmark':benchmark(a.device)
    if a.command=='prepare':prepare()
    if a.command=='run':run(a.device,a.tokens,a.variants,a.seed)


if __name__=='__main__':main()
