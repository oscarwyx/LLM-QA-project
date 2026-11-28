"""Bounded full-SFT learning curves and full-training-set descent diagnostics.

No validation-based selection, no sealed test, no changes to source checkpoints.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

os.environ.update(USE_TF='0', USE_FLAX='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import torch
import torch.nn.functional as F
import qa_smol135_control as core

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'output/experiments/smol135_fullsft_diagnostic_20261128'

def event(out, stage, **kw):
    value=dict(stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kw)
    core.save(out/'status.json', value)
    print(json.dumps(value), flush=True)

def deadline():
    if time.time() >= float(os.environ.get('SFT_STOP_AT', 'inf')):
        raise TimeoutError('Bounded allocation diagnostic deadline reached')

def ce(model, rows, device, backward=False):
    """Exact dataset token mean, FP32, dropout off; optional full gradient."""
    model.eval()
    if backward:model.zero_grad(set_to_none=True)
    n=sum(len(r['answer']) for r in rows)
    total=ans=eos=first=0.; na=ne=nf=0
    ctx=contextlib.nullcontext() if backward else torch.no_grad()
    with ctx:
        for off in range(0,len(rows),4):
            deadline(); rr=rows[off:off+4]
            x,mask,y=core.batch(rr,device,True)
            logits=model(input_ids=x,attention_mask=mask,use_cache=False).logits[:,:-1]
            target=y[:,1:]; valid=target!=-100
            losses=F.cross_entropy(logits[valid].float(),target[valid],reduction='none')
            assert torch.isfinite(losses).all()
            loss=losses.sum()
            if backward:(loss/n).backward()
            flat=target[valid]; is_eos=flat==model.config.eos_token_id
            total+=float(loss.detach()); eos+=float(losses[is_eos].detach().sum()); ne+=int(is_eos.sum())
            ans+=float(losses[~is_eos].detach().sum()); na+=int((~is_eos).sum())
            offsets=[];offset=0
            for r in rr:offsets.append(offset);offset+=len(r['answer'])
            first+=float(losses[offsets].detach().sum());nf+=len(rr)
    return dict(ce=total/n,answer_ce=ans/max(1,na),eos_ce=eos/max(1,ne),first_answer_ce=first/nf,
                questions=len(rows),target_tokens=n,answer_tokens=na,eos_tokens=ne)

def descent_probe(model, rows, opt, out, step, device):
    """Inspect exact CE descent and the next AdamW direction without stepping optimizer."""
    event(out,'full_training_gradient',step=step,questions=len(rows))
    metrics=ce(model,rows,device,True)
    named=list(model.named_parameters());params=[p for _,p in named]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    original=[p.detach().clone() for p in params]
    grad=[p.grad.detach().clone() for p in params]
    norm=math.sqrt(sum(float(g.double().square().sum()) for g in grad))
    weights=math.sqrt(sum(float(p.double().square().sum()) for p in original))
    groups={}
    for (name,_),g in zip(named,grad):
        group='embedding_or_head' if ('embed_tokens' in name or 'lm_head' in name) else ('norm' if 'norm' in name else 'projections')
        groups[group]=groups.get(group,0.)+float(g.double().square().sum())
    # Preview the true AdamW formula with a full-data gradient, clipping and saved moments.
    pg=opt.param_groups[0];b1,b2=pg['betas'];clip=min(1.,1./(norm+1e-6));ad=[]
    for p,g,w in zip(params,grad,original):
        state=opt.state.get(p,{});k=int(state.get('step',0))+1;gc=g*clip
        m=state.get('exp_avg',torch.zeros_like(g))*b1+(1-b1)*gc
        v=state.get('exp_avg_sq',torch.zeros_like(g))*b2+(1-b2)*gc.square()
        d=-pg['lr']*(m/(1-b1**k))/(torch.sqrt(v/(1-b2**k))+pg['eps'])-pg['lr']*pg['weight_decay']*w
        ad.append(d)
    adam_dot=sum(float((g.double()*d.double()).sum()) for g,d in zip(grad,ad))
    adam_norm=math.sqrt(sum(float(d.double().square().sum()) for d in ad))
    checks=[]
    try:
        for kind,amount in [('negative_gradient',.001),('negative_gradient',.01),('negative_gradient',.1),
                            ('positive_gradient',.001),('adam_full_gradient',.1),('adam_full_gradient',1.)]:
            with torch.no_grad():
                for p,w,g,d in zip(params,original,grad,ad):
                    if kind=='adam_full_gradient':p.copy_(w+amount*d)
                    else:p.copy_(w+(-1 if kind=='negative_gradient' else 1)*amount*g/max(norm,1e-30))
            value=ce(model,rows,device)
            predicted=amount*adam_dot if kind=='adam_full_gradient' else (-1 if kind=='negative_gradient' else 1)*amount*norm
            checks.append(dict(direction=kind,amount=amount,ce=value['ce'],ce_change=value['ce']-metrics['ce'],linear_predicted_change=predicted))
    finally:
        with torch.no_grad():
            for p,w in zip(params,original):p.copy_(w)
        assert all(torch.equal(p,w) for p,w in zip(params,original))
    central=(checks[3]['ce']-checks[0]['ce'])/.002
    result=dict(step=step,objective=metrics,gradient_norm=norm,weight_norm=weights,
        parameter_group_gradient_norm={k:math.sqrt(v) for k,v in groups.items()},
        normalized_gradient_central_difference=central,analytic_normalized_gradient_derivative=norm,
        checks=checks,adam_full_gradient_direction_norm=adam_norm,adam_full_gradient_dot=adam_dot,
        weights_exactly_restored=True,optimizer_unchanged=True,precision='IEEE FP32; full fixed training set; dropout off',
        caution='Adam preview uses full-data gradient with existing minibatch moments, not the exact next stochastic step. A failed finite step is not proof of stationarity or a local minimum.')
    core.save(out/f'descent_step{step}.json',result)
    model.zero_grad(set_to_none=True)
    return result

@torch.no_grad()
def language_check(model,device,out):
    model.eval();tok=core.tokenizer();prompts=[
        'The history of the city began in',
        'Scientists study the natural world by',
        'A train station is a place where',
        'The river flows through the valley and']
    records=[]
    for prompt in prompts:
        x=tok(prompt,return_tensors='pt').to(device)
        with core.amp(device):y=model.generate(**x,max_new_tokens=80,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
        records.append(dict(prompt=prompt,continuation=tok.decode(y[0,len(x['input_ids'][0]):],skip_special_tokens=True)))
    result=dict(language=core.language(model,device),samples=records,
                caution='Four fixed greedy continuations and held-out language CE; not a broad language benchmark.')
    core.save(out/'language_before.json',result)
    return result

def save_weights(model,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()},tmp);tmp.replace(path)
    return core.sha(path)

def run(task,plan,device,smoke=False):
    out=E/('smoke' if smoke else 'runs')/task['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():return
    source=ROOT/plan['models'][task['model']]['source'] if task['model']!='official' else 'official'
    sourcefile=core.MODEL/'model.safetensors' if source=='official' else source
    assert core.sha(sourcefile)==plan['models'][task['model']]['sha256']
    qa=ROOT/plan['qa_file'];assert core.sha(qa)==plan['qa_sha256']
    data=core.load(qa);train=data['train'][:8] if smoke else data['train'];valid=data['dev'][:4] if smoke else data['dev']
    core.OUT=ROOT/'output/experiments/smol135_control_20261126'
    model=core.build(source,device);model.requires_grad_(True)
    if device=='cuda':model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    torch.manual_seed(plan['seed']);params=list(model.parameters())
    assert sum(p.numel() for p in params if p.requires_grad)==134515008
    opt=torch.optim.AdamW(params,lr=task['lr'],weight_decay=plan['weight_decay'],fused=device=='cuda')
    core.save(out/'protocol.json',dict(task=task,plan_sha256=core.sha(E/'plan.json'),source_sha256=core.sha(sourcefile),
        trainable_parameters=sum(p.numel() for p in params),seed=plan['seed'],qa_sha256=core.sha(qa)))
    start=time.perf_counter();history=[];snapshots=[];orderhash=hashlib.sha256();step=0
    if not smoke:language_check(model,device,out)
    # A two-step per-worker smoke uses only training rows; independent ephemeral weights.
    epochs=1 if smoke else plan['epochs'];batchsize=4 if smoke else 16
    targetsteps=2 if smoke else epochs*math.ceil(len(train)/batchsize)
    evalsteps=[0,2] if smoke else plan['snapshot_steps']
    diagnosticsteps=[2] if smoke else plan['diagnostic_steps']
    def snapshot():
        event(out,'snapshot',step=step)
        diag=descent_probe(model,train,opt,out,step,device) if step in diagnosticsteps else None
        m=diag['objective'] if diag else ce(model,train,device)
        s=dict(step=step,epoch=step/(128 if not smoke else 2),train=m,validation=ce(model,valid,device),seconds=time.perf_counter()-start)
        if not smoke:
            model.gradient_checkpointing_disable()
            s['train128_f1']=core.evaluate(model,train[:128],device,out/f'train128_step{step}.json')
            s['validation_f1']=core.evaluate(model,valid,device,out/f'validation_step{step}.json')
            if step==targetsteps:s['train2048_f1']=core.evaluate(model,train,device,out/f'train2048_step{step}.json')
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            if step:s['checkpoint_sha256']=save_weights(model,out/'checkpoints'/f'step_{step}.pt')
        snapshots.append(s);core.save(out/'snapshots.json',snapshots)
    snapshot()
    for epoch in range(epochs):
        order=list(range(len(train)));random.Random(plan['seed']+epoch).shuffle(order)
        for off in range(0,len(order),batchsize):
            deadline();rr=[train[i] for i in order[off:off+batchsize]];nt=sum(len(r['answer']) for r in rr)
            orderhash.update('|'.join(r['qid'] for r in rr).encode())
            # Constant post-warmup LR keeps longer training from being confounded by a changed decay schedule.
            lr=task['lr']*min(1.,(step+1)/(2 if smoke else plan['warmup_steps']))
            opt.param_groups[0]['lr']=lr;model.train();opt.zero_grad(set_to_none=True);ls=0.
            for k in range(0,len(rr),4):
                x,mask,y=core.batch(rr[k:k+4],device,True)
                with core.amp(device):loss=core.sum_loss(model,x,mask,y)
                assert torch.isfinite(loss);(loss/nt).backward();ls+=float(loss.detach())
            gn=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step();step+=1
            history.append(dict(step=step,epoch=step/(128 if not smoke else 2),batch_ce=ls/nt,grad_norm_before_clip=gn,lr=lr,seconds=time.perf_counter()-start))
            if step%16==0 or smoke:core.save(out/'history.json',history);event(out,'training',**history[-1])
            if step in evalsteps:snapshot()
    assert step==targetsteps
    assert core.sha(sourcefile)==plan['models'][task['model']]['sha256']
    core.save(out/'result.json',dict(task=task,steps=step,seconds=time.perf_counter()-start,snapshots=snapshots,
        source_unchanged=True,order_sha256=orderhash.hexdigest(),smoke=smoke))
    event(out,'complete',step=step,seconds=time.perf_counter()-start)
    del opt,model,params;core.clear(device)

def main():
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int,default=0);p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda');a=p.parse_args()
    torch.set_num_threads(4)
    if a.device=='cuda':
        torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    plan=core.load(E/'plan.json');task=plan['tasks'][a.rank]
    try:run(task,plan,a.device,a.smoke)
    except Exception:
        out=E/('smoke' if a.smoke else 'runs')/task['id'];out.mkdir(parents=True,exist_ok=True)
        (out/'failure.txt').write_text(traceback.format_exc());event(out,'failed',error=traceback.format_exc());raise

if __name__=='__main__':main()
