import os, sys, json, math, random, time, re, string, hashlib, copy, shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import requests
import tokenizers
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import NFKC
import matplotlib.pyplot as plt

MODE = "smoke"  # "smoke" verifies plumbing; "pilot" is longer but still exploratory
SEED = 1337
EVALUATE_FINAL_HOLDOUT = False  # use only after freezing analysis and hyperparameters
CFG = dict(block_size=256, vocab_size=4000, n_layer=2, n_head=4, n_embd=128,
           dropout=0.0, batch_size=8, pretrain_steps=40, sft_steps=30,
           checkpoint_steps=[20, 40], train_examples=512, val_examples=64,
           max_eval_examples=16, val_batches=4, eval_every=10,
           pretrain_lr=3e-4, lora_lr=1e-3, full_sft_lr=1e-4,
           weight_decay=0.01, lora_rank=8, lora_alpha=16,
           lora_targets=["q_proj", "v_proj"], max_new_tokens=24,
           run_full_sft_control=True)
if MODE == "pilot":
    CFG.update(block_size=512, n_layer=4, n_embd=256, batch_size=8,
               pretrain_steps=2000, sft_steps=500, checkpoint_steps=[500, 1000, 2000],
               train_examples=10000, val_examples=512, max_eval_examples=128,
               val_batches=32, eval_every=100)
assert MODE in {"smoke", "pilot"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    torch.set_num_threads(min(4, os.cpu_count() or 1))
if MODE == "pilot" and device.type != "cuda":
    raise RuntimeError("Select a GPU runtime before running pilot mode.")
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
seed_all(SEED)
BASE = Path('/content') if Path('/content').is_dir() else Path.cwd()
DATA = BASE / 'squad_lora_data'; DATA.mkdir(exist_ok=True)
OUT = BASE / 'tiny_qa_lora_runs' / (time.strftime('%Y%m%d_%H%M%S') + '_' + MODE)
OUT.mkdir(parents=True, exist_ok=False)
VERSIONS = dict(python=sys.version, torch=torch.__version__, tokenizers=tokenizers.__version__,
                device=str(device), gpu=torch.cuda.get_device_name() if device.type=='cuda' else None)
print(json.dumps(dict(mode=MODE, config=CFG, environment=VERSIONS, output=str(OUT)), indent=2))


SQUAD_URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
def download_json(name):
    path = DATA / name
    if not path.exists():
        response = requests.get(SQUAD_URL + name, timeout=120)
        response.raise_for_status()
        payload = response.json()  # validate before caching
        path.write_text(json.dumps(payload), encoding='utf-8')
    return json.loads(path.read_text())

articles = download_json('train-v1.1.json')['data']
articles = sorted(articles, key=lambda a: a['title'])
random.Random(SEED).shuffle(articles)
n_val = max(1, round(len(articles) * .1))
val_articles, train_articles = articles[:n_val], articles[n_val:]
assert not ({a['title'] for a in train_articles} & {a['title'] for a in val_articles})
def flatten(items):
    return [dict(title=a['title'], context=p['context'], question=q['question'],
                 answers=list(dict.fromkeys(ans['text'] for ans in q['answers'])), qid=q['id'])
            for a in items for p in a['paragraphs'] for q in p['qas'] if q['answers']]
def context_hash(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
val_all = flatten(val_articles)
heldout_hashes = {context_hash(e['context']) for e in val_all}
train_all = [e for e in flatten(train_articles) if context_hash(e['context']) not in heldout_hashes]
random.Random(SEED + 1).shuffle(train_all)
random.Random(SEED + 2).shuffle(val_all)
assert train_all and val_all
manifest = dict(train_titles=sorted(a['title'] for a in train_articles),
                validation_titles=sorted(a['title'] for a in val_articles),
                official_test='dev-v1.1.json (reserved, not used for selection)',
                source_sha256=hashlib.sha256((DATA/'train-v1.1.json').read_bytes()).hexdigest())
(OUT/'split_manifest.json').write_text(json.dumps(manifest, indent=2))
print('Train/validation articles:', len(train_articles), len(val_articles))
print('Train/validation QA candidates:', len(train_all), len(val_all))


tokenizer = Tokenizer(BPE(unk_token='<unk>'))
tokenizer.normalizer = NFKC()
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()
SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']
tokenizer_train = train_all[:max(2000, CFG['train_examples'])]
def tokenizer_corpus():
    yield from dict.fromkeys(e['context'] for e in tokenizer_train)
    for e in tokenizer_train:
        yield e['question']; yield e['answers'][0]
tokenizer.train_from_iterator(tokenizer_corpus(), trainer=BpeTrainer(
    vocab_size=CFG['vocab_size'], min_frequency=2, special_tokens=SPECIAL, show_progress=False))
tokenizer.save(str(OUT/'tokenizer.json'))
PAD, BOS, EOS = [tokenizer.token_to_id(t) for t in SPECIAL[:3]]
EOS_ID = EOS  # compatibility with the original course GPT.generate helper
def encode(text): return tokenizer.encode(text).ids
def prompt_ids(e):
    return [BOS] + encode('Context: ' + e['context'] + '\nQuestion: ' + e['question'] + '\nAnswer:')
def prepare(examples, limit):
    selected, checked, rejected = [], 0, 0
    for e in examples:
        checked += 1
        p = prompt_ids(e)
        if len(p) + CFG['max_new_tokens'] > CFG['block_size']:
            rejected += 1; continue
        selected.append(dict(e, prompt=p, answer_ids=encode(' ' + e['answers'][0]) + [EOS]))
        if len(selected) == limit: break
    return selected, dict(checked=checked, rejected_long_prompt=rejected, selected=len(selected))
train_qa, train_filter = prepare(train_all, CFG['train_examples'])
val_qa, val_filter = prepare(val_all, CFG['val_examples'])
assert len(train_qa) >= CFG['batch_size'] and len(val_qa) >= 8, 'Too few short-context examples'
assert not ({context_hash(e['context']) for e in train_qa} & {context_hash(e['context']) for e in val_qa})
def lm_tokens(examples):
    result=[]
    for context in dict.fromkeys(e['context'] for e in examples):
        result.extend([BOS] + encode(context) + [EOS])
    return torch.tensor(result, dtype=torch.long)
train_lm_tokens, val_lm_tokens = lm_tokens(train_qa), lm_tokens(val_qa)
class LMDataset(Dataset):
    def __init__(self, tokens): self.tokens=tokens
    def __len__(self): return (len(self.tokens)-1)//CFG['block_size']
    def __getitem__(self, i):
        s=i*CFG['block_size']; t=self.tokens[s:s+CFG['block_size']+1]
        return t[:-1], t[1:]
class QADataset(Dataset):
    def __init__(self, examples):
        self.examples=[e for e in examples if len(e['prompt'])+len(e['answer_ids']) <= CFG['block_size']+1]
    def __len__(self): return len(self.examples)
    def __getitem__(self, i):
        e=self.examples[i]; p=e['prompt']; a=e['answer_ids']; ids=p+a
        labels=[-100]*len(p)+a
        return torch.tensor(ids[:-1]), torch.tensor(labels[1:])
def collate(batch):
    length=max(len(x) for x,y in batch)
    x=torch.full((len(batch),length),PAD,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,(a,b) in enumerate(batch): x[i,:len(a)]=a; y[i,:len(b)]=b
    return x,y
train_lm, val_lm = LMDataset(train_lm_tokens), LMDataset(val_lm_tokens)
train_qa_ds, val_qa_ds = QADataset(train_qa), QADataset(val_qa)
assert min(len(train_lm),len(val_lm),len(train_qa_ds),len(val_qa_ds)) > 0
data_report=dict(train_filter=train_filter, validation_filter=val_filter,
                 pretraining_unique_contexts=len(set(e['context'] for e in train_qa)),
                 pretraining_corpus_tokens=len(train_lm_tokens),
                 sft_train_examples=len(train_qa_ds), sft_val_nll_examples=len(val_qa_ds),
                 generation_answer_budget_coverage=np.mean([len(e['answer_ids'])<=CFG['max_new_tokens'] for e in val_qa]))
(OUT/'data_report.json').write_text(json.dumps(data_report, indent=2))
(OUT/'selected_ids.json').write_text(json.dumps(dict(train=[e['qid'] for e in train_qa], validation=[e['qid'] for e in val_qa])))
print(json.dumps(data_report, indent=2))


class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
                 .view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = self.attn_dropout(F.softmax(attn, dim=-1))
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float = 0.1
    bias: bool = False


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            blocks=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=LayerNorm(config.n_embd, config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                fan_in = parameter.shape[1] * 2 * config.n_layer
                nn.init.normal_(parameter, mean=0.0, std=1 / math.sqrt(fan_in))
            elif name.endswith("wte.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=1 / math.sqrt(module.weight.shape[1]))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
            n -= self.transformer.wte.weight.numel()
        return n

    def forward(self, idx, targets=None, all_logits=False):
        B, T = idx.shape
        assert T <= self.config.block_size
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))
        for block in self.transformer.blocks:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x if (targets is not None or all_logits) else x[:, [-1], :])
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def configure_optimizer(self, lr, weight_decay, betas=(0.9, 0.99)):
        params = {n: p for n, p in self.named_parameters() if p.requires_grad}
        decay = [p for _, p in params.items() if p.dim() >= 2]
        no_decay = [p for _, p in params.items() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < values[:, [-1]]] = -float("inf")
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == EOS_ID:
                break
        return idx


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__(); self.base=base; self.scale=alpha/rank
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        self.base.requires_grad_(False)
    def forward(self,x): return self.base(x)+F.linear(F.linear(x,self.A),self.B)*self.scale
def add_lora(model):
    model.requires_grad_(False)
    for block in model.transformer.blocks:
        for name in CFG['lora_targets']:
            setattr(block.attn,name,LoRALinear(getattr(block.attn,name),CFG['lora_rank'],CFG['lora_alpha']))
    return model
model_config=GPTConfig(CFG['block_size'],tokenizer.get_vocab_size(),CFG['n_layer'],CFG['n_head'],CFG['n_embd'],CFG['dropout'],False)
def new_base(state=None):
    m=GPT(model_config).to(device)
    if state is not None: m.load_state_dict(state)
    return m
def cpu_state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def frozen_digest(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if not p.requires_grad: h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
seed_all(SEED)
probe=new_base().eval(); tiny=torch.tensor([[BOS,EOS,BOS,EOS]],device=device)
before=probe(tiny,all_logits=True)[0].detach()
add_lora(probe)
torch.testing.assert_close(before,probe(tiny,all_logits=True)[0],rtol=0,atol=0)
digest=frozen_digest(probe)
optim=torch.optim.AdamW([p for p in probe.parameters() if p.requires_grad],lr=1e-3)
_,loss=probe(tiny,torch.tensor([[EOS,BOS,EOS,BOS]],device=device)); loss.backward(); optim.step()
assert frozen_digest(probe)==digest
assert any(p.detach().abs().sum()>0 for n,p in probe.named_parameters() if n.endswith('.B'))
check=QADataset(train_qa[:1])[0]; e=train_qa[0]; boundary=len(e['prompt'])-1
assert (check[1][:boundary]==-100).all() and check[1][boundary].item()==e['answer_ids'][0]
assert check[1][-1].item()==EOS
print('PASS: LoRA identity, frozen base unchanged, adapter update, answer shift and EOS mask')
del probe,optim


def loader(ds, shuffle=False, seed=SEED):
    return DataLoader(ds,batch_size=CFG['batch_size'],shuffle=shuffle,collate_fn=collate,
                      num_workers=0,generator=torch.Generator().manual_seed(seed))
@torch.inference_mode()
def nll(model,ds):
    previous=model.training; model.eval(); total=0.; count=0
    for i,(x,y) in enumerate(loader(ds)):
        if i>=CFG['val_batches']: break
        x,y=x.to(device),y.to(device); _,loss=model(x,y)
        n=int((y!=-100).sum()); total+=float(loss)*n; count+=n
    model.train(previous)
    assert count>0
    return total/count
def normalize(s):
    s=''.join(c for c in s.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def score(pred,answers):
    p=normalize(pred); pt=p.split(); best_em=best_f1=0.
    for a in answers:
        a=normalize(a); at=a.split(); best_em=max(best_em,float(p==a))
        overlap=sum((Counter(pt)&Counter(at)).values())
        f1=(2*overlap/(len(pt)+len(at))) if pt and at else float(pt==at)
        best_f1=max(best_f1,f1)
    return best_em,best_f1
@torch.inference_mode()
def evaluate_qa(model,examples=None):
    previous=model.training; model.eval(); rows=[]
    for e in (val_qa if examples is None else examples)[:CFG['max_eval_examples']]:
        x=torch.tensor([e['prompt']],device=device); answer=[]
        for _ in range(CFG['max_new_tokens']):
            logits,_=model(x); token=int(logits[0,-1].argmax())
            if token==EOS: break
            answer.append(token); x=torch.cat([x,x.new_tensor([[token]])],dim=1)
        pred=tokenizer.decode(answer,skip_special_tokens=True); em,f1=score(pred,e['answers'])
        rows.append(dict(qid=e['qid'],question=e['question'],prediction=pred,answers=e['answers'],em=em,f1=f1))
    model.train(previous)
    return dict(em=100*np.mean([r['em'] for r in rows]),f1=100*np.mean([r['f1'] for r in rows]),n=len(rows)),rows
def train(model,ds,val_ds,steps,lr,name,checkpoint_steps=()):
    seed_all(SEED+10)
    opt=model.configure_optimizer(lr,CFG['weight_decay'])
    dl=loader(ds,True,SEED+20); it=iter(dl); history=[]; saved=[]
    inputs=targets=positions=0; start=time.perf_counter()
    def record(step):
        row=dict(step=step,val_nll=nll(model,val_ds),input_tokens=inputs,target_tokens=targets,padded_positions=positions)
        history.append(row); print(name,json.dumps(row),flush=True)
    record(0)
    for step in range(1,steps+1):
        try: x,y=next(it)
        except StopIteration: it=iter(dl); x,y=next(it)
        x,y=x.to(device),y.to(device)
        warm=max(1,steps//10)
        factor=step/warm if step<=warm else .1+.9*.5*(1+math.cos(math.pi*(step-warm)/max(1,steps-warm)))
        for group in opt.param_groups: group['lr']=lr*factor
        model.train(); opt.zero_grad(set_to_none=True); _,loss=model(x,y)
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss in {name}, step {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        inputs+=int((x!=PAD).sum()); targets+=int((y!=-100).sum()); positions+=x.numel()
        if step%CFG['eval_every']==0 or step==steps or step in checkpoint_steps: record(step)
        if step in checkpoint_steps:
            path=OUT/f'pretrain_step_{step}.pt'
            torch.save(dict(model=cpu_state(model),model_config=asdict(model_config),step=step,input_tokens=inputs),path)
            saved.append(path)
        (OUT/f'{name}_history.json').write_text(json.dumps(history,indent=2)) if step%CFG['eval_every']==0 else None
    if device.type=='cuda': torch.cuda.synchronize()
    (OUT/f'{name}_history.json').write_text(json.dumps(history,indent=2))
    return dict(history=history,seconds=time.perf_counter()-start,input_tokens=inputs,
                target_tokens=targets,padded_positions=positions),saved


seed_all(SEED)
base=new_base()
pretrain_result,checkpoint_paths=train(base,train_lm,val_lm,CFG['pretrain_steps'],CFG['pretrain_lr'],
                                     'pretrain',CFG['checkpoint_steps'])
del base
if device.type=='cuda': torch.cuda.empty_cache()
print('Saved checkpoints:',[p.name for p in checkpoint_paths])


results=[]
def adapt_checkpoint(path,method):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    seed_all(SEED+30); model=new_base(ckpt['model'])
    lm_before=nll(model,val_lm); qa_before=nll(model,val_qa_ds)
    before_metrics,_=evaluate_qa(model)
    seed_all(SEED+31)
    if method=='lora': add_lora(model)
    digest=frozen_digest(model) if method=='lora' else None
    total=sum(p.numel() for p in model.parameters()); active=sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(method,'checkpoint',ckpt['step'],'trainable',active,'/',total,flush=True)
    name=f'{method}_pt{ckpt["step"]}'
    trained,_=train(model,train_qa_ds,val_qa_ds,CFG['sft_steps'],CFG['lora_lr'] if method=='lora' else CFG['full_sft_lr'],name)
    if method=='lora': assert frozen_digest(model)==digest, 'Frozen base changed!'
    lm_after=nll(model,val_lm); metrics,predictions=evaluate_qa(model)
    (OUT/f'{name}_predictions.json').write_text(json.dumps(predictions,indent=2))
    torch.save(dict(model=cpu_state(model),model_config=asdict(model_config),method=method,
                    lora_rank=CFG['lora_rank'],lora_alpha=CFG['lora_alpha'],lora_targets=CFG['lora_targets'],
                    pretrained_checkpoint=path.name),OUT/f'{name}.pt')
    row=dict(method=method,pretrain_step=ckpt['step'],pretrain_input_tokens=ckpt['input_tokens'],
             pretrain_val_nll=lm_before,qa_nll_before=qa_before,qa_nll_after=nll(model,val_qa_ds),
             lm_nll_after=lm_after,lm_nll_change=lm_after-lm_before,
             qa_before=before_metrics,qa_after=metrics,trainable_parameters=active,total_parameters=total,
             frozen_base_unchanged=True if method=='lora' else None,training=trained)
    results.append(row)
    (OUT/'results.json').write_text(json.dumps(dict(config=CFG,mode=MODE,seed=SEED,
        model_config=asdict(model_config),environment=VERSIONS,data=data_report,runs=results),indent=2))
    print('RESULT',json.dumps({k:v for k,v in row.items() if k!='training'}),flush=True)
    del model
    if device.type=='cuda': torch.cuda.empty_cache()
for path in checkpoint_paths: adapt_checkpoint(path,'lora')
if CFG['run_full_sft_control']: adapt_checkpoint(checkpoint_paths[-1],'full_sft')
assert len(results)==len(checkpoint_paths)+int(CFG['run_full_sft_control'])
print('PIPELINE_COMPLETE — smoke results are not scientific evidence.' if MODE=='smoke' else 'PILOT_COMPLETE')


import pandas as pd
table=pd.DataFrame([dict(method=r['method'],pretrain_step=r['pretrain_step'],
                        pretrain_nll=r['pretrain_val_nll'],qa_nll=r['qa_nll_after'],
                        EM=r['qa_after']['em'],F1=r['qa_after']['f1'],
                        forgetting=r['lm_nll_change'],trainable=r['trainable_parameters']) for r in results])
print(table.to_string(index=False)); table.to_csv(OUT/'summary.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4))
for r in results:
    h=r['training']['history']; ax.plot([x['step'] for x in h],[x['val_nll'] for x in h],marker='o',label=f"{r['method']} PT={r['pretrain_step']}")
ax.set(xlabel='SFT steps (equal data order)',ylabel='QA validation NLL',title=f'{MODE}: adaptation curves'); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT/'learning_curves.png',dpi=160); plt.show()
archive=shutil.make_archive(str(OUT),'zip',OUT)
print('Artifacts:',OUT,'\nZIP:',archive)
try:
    from IPython.display import display,FileLink
    display(FileLink(archive))
except ImportError: pass
# In Colab, optionally download with:
# from google.colab import files
# files.download(archive)


FINAL_RUN_NAME = None  # e.g. "lora_pt2000"; do not choose using holdout scores
if EVALUATE_FINAL_HOLDOUT:
    assert FINAL_RUN_NAME, 'Set the selected run before evaluating the holdout.'
    test_articles=download_json('dev-v1.1.json')['data']
    assert not ({a['title'] for a in test_articles} & set(manifest['train_titles']+manifest['validation_titles']))
    test_all=flatten(test_articles)
    assert not ({context_hash(e['context']) for e in test_all} & {context_hash(e['context']) for e in train_all})
    random.Random(SEED+99).shuffle(test_all)
    test_qa,test_filter=prepare(test_all,CFG['val_examples'])
    selected=torch.load(OUT/f'{FINAL_RUN_NAME}.pt',map_location='cpu',weights_only=True)
    model=new_base()
    if selected['method']=='lora': add_lora(model)
    model.load_state_dict(selected['model'])
    test_metrics,predictions=evaluate_qa(model,test_qa)
    (OUT/'final_holdout.json').write_text(json.dumps(dict(run=FINAL_RUN_NAME,metrics=test_metrics,filter=test_filter,predictions=predictions),indent=2))
    print(test_metrics)
    archive=shutil.make_archive(str(OUT),'zip',OUT)
else:
    print('Reserved holdout untouched.')
