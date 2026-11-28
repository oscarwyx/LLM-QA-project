"""Matched LoRA baseline. Run on Colab CUDA; no pretraining mutations."""
import argparse, copy, gc, hashlib, json, math, pathlib, random, re, string, time
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
from tiny_architecture import GPT, GPTConfig

REV='93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
def save(path,obj):
    path=pathlib.Path(path);p=path.with_suffix('.tmp');p.write_text(json.dumps(obj,indent=2));p.replace(path)
def norm(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in s.lower() if c not in string.punctuation)).split())
def score(text,refs):
    a=norm(text);em=f1=0.
    for ref in refs:
        b=norm(ref);aa=a.split();bb=b.split();em=max(em,float(a==b))
        overlap=sum((Counter(aa)&Counter(bb)).values())
        f1=max(f1,2*overlap/(len(aa)+len(bb)) if aa and bb else float(aa==bb))
    return em,f1
class SharedLoRA(nn.Module):
    def __init__(self,base,r=16,alpha=32):
        super().__init__();self.base=base;self.scale=alpha/r
        self.A=nn.Parameter(torch.empty(r,base.in_features));self.B=nn.Parameter(torch.zeros(base.out_features,r))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.A),self.B)*self.scale
def inject(m):
    for p in m.parameters():p.requires_grad=False
    modules=[(name,layer) for name,layer in m.named_modules() if isinstance(layer,nn.Linear) and name.split('.')[-1] in ['q_proj','v_proj']]
    assert modules
    for name,layer in modules:
        parent,key=name.rsplit('.',1);setattr(m.get_submodule(parent),key,SharedLoRA(layer))
    return [name for name,_ in modules]
def frozen_hash(m):
    h=hashlib.sha256()
    for name,p in m.named_parameters():
        if not p.requires_grad:h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='tiny_smol_matched_bundle');ap.add_argument('--out',default='matched_lora_results')
    ap.add_argument('--steps',type=int,default=500);ap.add_argument('--lrs',type=float,nargs='+',default=[3e-4,1e-3]);ap.add_argument('--seeds',type=int,nargs='+',default=[17101])
    ap.add_argument('--models',nargs='+',default=['tiny','smol']);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    assert torch.cuda.is_available(),'Select a GPU runtime in Colab.'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda';data=pathlib.Path(a.data);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    raw=json.loads((data/'qa_data.json').read_text())
    assert {r['title'] for r in raw['train']}.isdisjoint(r['title'] for r in raw['dev'])
    tiny_tok=Tokenizer.from_file(str(data/'tokenizer.json'))
    smol_tok=AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M',revision=REV)
    smol_tok.pad_token=smol_tok.eos_token
    ids={s:tiny_tok.token_to_id(s) for s in ['<bos>','<eos>','<pad>']}
    def prepare(rows,kind):
        result=[]
        for row in rows:
            text='Context: '+row['context']+'\nQuestion: '+row['question']+'\nAnswer:'
            if kind=='tiny':
                prompt=[ids['<bos>']]+tiny_tok.encode(text).ids;answer=tiny_tok.encode(' '+row['answers'][0]).ids+[ids['<eos>']]
                assert len(prompt)+len(answer)<=257
                budget=min(64,257-len(prompt))
            else:
                prompt=[smol_tok.bos_token_id]+smol_tok.encode(text,add_special_tokens=False)
                answer=smol_tok.encode(' '+row['answers'][0],add_special_tokens=False)+[smol_tok.eos_token_id];budget=64
            result.append(dict(**row,prompt=prompt,answer=answer,budget=budget))
        return result
    def build(kind,seed):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        if kind=='tiny':
            ck=torch.load(data/'tiny68m.pt',map_location='cpu',weights_only=True)
            m=GPT(GPTConfig(**ck['model_config']));m.load_state_dict(ck['model'],strict=True)
        else:m=AutoModelForCausalLM.from_pretrained('HuggingFaceTB/SmolLM2-135M',revision=REV,dtype=torch.float32,attn_implementation='sdpa')
        # Reset RNG after loading so adapter initialization is not coupled to constructor RNG.
        torch.manual_seed(seed);names=inject(m);return m.to(device),names
    def batch(rows,kind):
        t=max(len(r['prompt'])+len(r['answer'])-1 for r in rows)
        pad=ids['<pad>'] if kind=='tiny' else smol_tok.pad_token_id
        x=torch.full((len(rows),t),pad,dtype=torch.long);y=torch.full_like(x,-100);mask=torch.zeros_like(x)
        for i,r in enumerate(rows):
            seq=r['prompt']+r['answer'];n=len(seq)-1;x[i,:n]=torch.tensor(seq[:-1]);mask[i,:n]=1
            start=len(r['prompt'])-1;y[i,start:start+len(r['answer'])]=torch.tensor(r['answer'])
        return x.to(device),y.to(device),mask.to(device)
    def loss(m,rows,kind):
        x,y,mask=batch(rows,kind);valid=y!=-100
        if kind=='tiny':logits=m(x,all_logits=True)[0][valid]
        else:logits=m.lm_head(m.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state[valid])
        return F.cross_entropy(logits,y[valid]),int(valid.sum()),int(mask.sum())
    def validate(m,rows,kind):
        m.eval()
        with torch.no_grad():
            actual,_,_=loss(m,rows,kind)
            if kind=='tiny':
                x,y,_=batch(rows,kind);reference=m(x,y)[1]
            else:
                t=max(len(r['prompt'])+len(r['answer']) for r in rows)
                x=torch.full((len(rows),t),smol_tok.pad_token_id,dtype=torch.long,device=device);labels=torch.full_like(x,-100);mask=torch.zeros_like(x)
                for i,r in enumerate(rows):
                    seq=r['prompt']+r['answer'];x[i,:len(seq)]=torch.tensor(seq,device=device);mask[i,:len(seq)]=1
                    labels[i,len(r['prompt']):len(seq)]=torch.tensor(r['answer'],device=device)
                reference=m(input_ids=x,attention_mask=mask,labels=labels,use_cache=False).loss
            torch.testing.assert_close(actual,reference,rtol=3e-5,atol=3e-5)
        return float(abs(actual-reference))
    @torch.inference_mode()
    def evaluate(m,rows,kind,path):
        m.eval();records=[]
        if kind=='tiny':
            preds=[]
            for r in rows:
                seq=torch.tensor([r['prompt']],device=device);tokens=[];stopped=False
                for _ in range(r['budget']):
                    v=int(m(seq)[0][0,-1].argmax())
                    if v==ids['<eos>']:stopped=True;break
                    tokens.append(v);seq=torch.cat([seq,torch.tensor([[v]],device=device)],dim=1)
                preds.append((tiny_tok.decode(tokens,skip_special_tokens=True),stopped))
        else:
            preds=[]
            for i in range(0,len(rows),8):
                rr=rows[i:i+8];t=max(len(r['prompt']) for r in rr)
                x=torch.full((len(rr),t),smol_tok.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(x)
                for j,r in enumerate(rr):x[j,-len(r['prompt']):]=torch.tensor(r['prompt'],device=device);mask[j,-len(r['prompt']):]=1
                output=m.generate(input_ids=x,attention_mask=mask,max_new_tokens=64,do_sample=False,
                                  pad_token_id=smol_tok.pad_token_id,eos_token_id=smol_tok.eos_token_id,use_cache=True)
                for seq in output[:,t:].tolist():
                    stopped=smol_tok.eos_token_id in seq
                    if stopped:seq=seq[:seq.index(smol_tok.eos_token_id)]
                    preds.append((smol_tok.decode(seq,skip_special_tokens=True),stopped))
        for r,(text,stopped) in zip(rows,preds):
            em,f1=score(text,r['answers']);records.append(dict(qid=r['qid'],question=r['question'],answers=r['answers'],prediction=text,em=em,f1=f1,eos=stopped))
        metrics={k:100*sum(r[k] for r in records)/len(records) for k in ['em','f1']}
        metrics.update(n=len(records),eos_count=sum(r['eos'] for r in records))
        save(path,dict(metrics=metrics,predictions=records));print(path.name,metrics,flush=True);return metrics
    protocol=dict(config=vars(a),gpu=torch.cuda.get_device_name(),torch=torch.__version__,precision='FP32',
                  lora=dict(rank=16,alpha=32,dropout=0,targets=['q_proj','v_proj'],implementation='SharedLoRA'),
                  schedule='linear warmup 20; cosine to 0.1 over fixed 500-step horizon',batch_size=8,
                  limitations=['Native tokenizers and architectures differ; same rank does not match trainable parameter counts.',
                               'Historical reused development subset, not final untouched test.',
                               'Tiny generation capped by 256-token context; EOS/length coverage reported.',
                               'Checkpoint comparisons are exploratory, not causal evidence about pretraining.'])
    save(out/'protocol.json',protocol)
    for kind in a.models:
      tr=prepare(raw['train'],kind);dv=prepare(raw['dev'],kind)
      if a.smoke:tr=tr[:8];dv=dv[:2]
      for seed in a.seeds:
       for lr in a.lrs:
        dest=out/f'{kind}_seed{seed}_lr{lr:g}';dest.mkdir(exist_ok=True)
        if (dest/'complete.json').exists():continue
        m,names=build(kind,seed);check=validate(m,tr[:2],kind);frozen=frozen_hash(m)
        save(dest/'model_info.json',dict(total_parameters=sum(p.numel() for p in m.parameters()),
              adapter_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),targets=names,loss_reference_error=check,
              max_prompt=max(len(r['prompt']) for r in dv),answer_fits_budget=sum(len(r['answer'])<=r['budget'] for r in dv)))
        print('START',kind,seed,lr,'GPU',torch.cuda.get_device_name(),flush=True)
        result={'baseline':evaluate(m,dv,kind,dest/'before_dev.json'),'snapshots':{}}
        rng=random.Random(seed+1);order=list(range(len(tr)));rng.shuffle(order);cursor=0;stream=hashlib.sha256()
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=lr,betas=(.9,.99),weight_decay=.01)
        steps=2 if a.smoke else a.steps;targets=inputs=0;history=[];start=time.perf_counter()
        for step in range(steps):
            if cursor+8>len(order):rng.shuffle(order);cursor=0
            rr=[tr[i] for i in order[cursor:cursor+8]];cursor+=8
            stream.update('|'.join(r['qid'] for r in rr).encode())
            factor=(step+1)/20 if step<20 else .1+.9*.5*(1+math.cos(math.pi*(step-20)/480))
            for group in opt.param_groups:group['lr']=lr*factor
            m.train();opt.zero_grad(set_to_none=True);l,nt,ni=loss(m,rr,kind);assert torch.isfinite(l)
            l.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(gn);opt.step();targets+=nt;inputs+=ni
            if (step+1)%50==0 or step+1==steps:
                h=dict(step=step+1,loss=float(l.detach()),elapsed=time.perf_counter()-start,answer_tokens=targets,input_tokens=inputs)
                history.append(h);save(dest/'history.json',history);print('TRAIN',kind,lr,h,flush=True)
            if step+1 in [100,500] or step+1==steps:
                stage=dest/f'step{step+1}';stage.mkdir(exist_ok=True)
                snapshot=dict(dev=evaluate(m,dv,kind,stage/'dev.json'),train64=evaluate(m,tr[:64],kind,stage/'train64.json'))
                snapshot['no_context']=evaluate(m,prepare([dict(r,context='') for r in (raw['dev'][:2] if a.smoke else raw['dev'])],kind),kind,stage/'no_context.json')
                snapshot['synthetic']=evaluate(m,prepare(raw['synthetic'],kind),kind,stage/'synthetic.json')
                snapshot['data_order_sha256']=stream.hexdigest()
                torch.save({n:p.detach().cpu() for n,p in m.named_parameters() if p.requires_grad},stage/'adapter.pt')
                result['snapshots'][str(step+1)]=snapshot;save(dest/'partial.json',result)
        assert frozen_hash(m)==frozen;result['frozen_base_unchanged']=True;save(dest/'complete.json',result)
        del m,opt,l;gc.collect();torch.cuda.empty_cache()
    print('ALL_MATCHED_RUNS_COMPLETE',out,flush=True)
if __name__=='__main__':main()
