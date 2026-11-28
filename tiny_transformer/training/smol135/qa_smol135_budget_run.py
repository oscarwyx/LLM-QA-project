"""Three-seed budget replication, one seed per bounded four-GPU allocation."""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import signal
import time
from datetime import timedelta
from pathlib import Path

os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import qa_smol135_control as core
from peft import LoraConfig, TaskType, get_peft_model

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'output/experiments/smol135_budget_coherence_20261127'
STOP = False


def stop_handler(*_):
    global STOP
    STOP = True


def statistics(k):
    n=len(k);diag=float(np.trace(k));total=float(k.sum())
    assert diag>0 and np.isfinite(k).all()
    c=(total-diag)/((n-1)*diag)
    alpha=total/(n*diag)
    norms=np.sqrt(np.maximum(np.diag(k),1e-30))
    cosine=k/np.outer(norms,norms)
    result=dict(coherence=c,alpha=alpha,m_coherence=n*alpha,
        mean_squared_norm=diag/n,mean_offdiag=(total-diag)/(n*(n-1)),
        cosine_stiffness=float((cosine.sum()-np.trace(cosine))/(n*(n-1))))
    assert abs(n*alpha-(1+(n-1)*c))<1e-8
    return result


def answer_loss(model,row,answer):
    rr=dict(row,answer=answer)
    x,mask,y=core.batch([rr],'cuda',True)
    logits=model(input_ids=x,attention_mask=mask,use_cache=False).logits
    begin=len(row['prompt'])-1
    labels=torch.tensor(answer,device='cuda')
    loss=torch.nn.functional.cross_entropy(logits[0,begin:begin+len(answer)].float(),labels,reduction='none')
    assert len(loss)>1 and torch.isfinite(loss).all()
    return loss[:-1].mean(),dict(answer_nll=float(loss[:-1].mean().detach()),
        with_eos_nll=float(loss.mean().detach()),first_nll=float(loss[0].detach()),answer_tokens=len(answer)-1)


def probe(source,out,seed,plan):
    dest=out/'probes'/f'seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return
    began=time.monotonic();rows=core.load(E/'probe_train.json')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=core.build(str(source),'cuda');torch.manual_seed(seed)
    hp=core.DEFAULT_TRAINING
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=hp['lora_r'],
        lora_alpha=hp['lora_alpha'],lora_dropout=hp['lora_dropout'],target_modules=hp['target_modules'],bias='none'))
    model.eval()
    bp=[p for n,p in model.named_parameters() if p.requires_grad and 'lora_B' in n]
    ap=[p for n,p in model.named_parameters() if p.requires_grad and 'lora_A' in n]
    assert all(torch.count_nonzero(p)==0 for p in bp)
    kernels={};metrics={};records={}
    for condition in ['correct','wrong_answer']:
        gg=[];rr=[]
        for i,row in enumerate(rows):
            model.zero_grad(set_to_none=True)
            ans=row['answer'] if condition=='correct' else row['wrong_answer']
            loss,info=answer_loss(model,row,ans);loss.backward()
            if i==0:assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in ap)
            gg.append(torch.cat([p.grad.detach().reshape(-1).cpu() for p in bp]).numpy())
            rr.append(dict(qid=row['qid'],title=row['title'],**info))
            del loss
        g=np.stack(gg)
        k=(g@g.T).astype(np.float64)
        # Independent sum-based check; validates normalization and off-diagonal subtraction.
        s=g.astype(np.float64).sum(0)
        direct=(s@s-np.square(g.astype(np.float64)).sum())/((len(g)-1)*np.square(g.astype(np.float64)).sum())
        assert abs(direct-statistics(k)['coherence'])<1e-6
        kernels[condition]=k;records[condition]=rr
        metrics[condition]={f'n{n}':dict(statistics(k[:n,:n]),
            answer_nll=float(np.mean([v['answer_nll'] for v in rr[:n]]))) for n in [64,128]}
        del g,gg,s
    np.savez_compressed(dest/'kernels.npz',**kernels)
    core.save(dest/'answer_records.json',records)
    core.save(dest/'result.json',dict(metrics=metrics,seed=seed,
        source_sha256=core.sha(source),probe_sha256=plan['hashes']['probe'],
        lora_config=hp,precision='FP32, TF32 off, dropout off',
        initial_B_zero=True,initial_A_gradients_zero=True,base_updated=False,
        seconds=time.monotonic()-began,validation_labels_used=False))
    del model,bp,ap;core.clear('cuda')
    torch.backends.cuda.matmul.allow_tf32=True


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--stop-at',type=float,required=True);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    plan=core.load(E/'plan.json');assert args.seed in plan['init_seeds']
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==4
    torch.cuda.set_device(local);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    dist.init_process_group('nccl',timeout=timedelta(minutes=30))
    signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGUSR1,stop_handler)
    out=(E/'smoke' if args.smoke else E)/f'init{args.seed}';out.mkdir(parents=True,exist_ok=True)
    core.OUT=out;core.report=lambda:None
    def event(stage,**kw):
        obj=dict(stage=stage,rank=rank,init_seed=args.seed,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        core.save(out/f'status_rank{rank}.json',obj)
        if rank==0:core.save(out/'status.json',obj)
        print(json.dumps(obj),flush=True)
    core.event=event
    if rank==0:
        for name,expected in plan['dependencies'].items():assert core.sha(ROOT/name)==expected,(name,'source changed')
        assert core.sha(E/'qa_data.json')==plan['hashes']['qa']
        assert core.sha(E/'probe_train.json')==plan['hashes']['probe']
        assert core.sha(core.MODEL/'config.json')==plan['hashes']['config']
        assert core.sha(core.MODEL/'tokenizer.json')==plan['hashes']['tokenizer']
        assert core.sha(ROOT/plan['pretraining']['corpus'])==plan['pretraining']['corpus_sha256']
        for name,src in [('qa_data.json',E/'qa_data.json'),('wiki_validation.npy',ROOT/'output/experiments/smol135_control_20261126/wiki_validation.npy')]:
            dst=out/name
            if not dst.exists():dst.symlink_to(src)
        hp=core.DEFAULT_TRAINING
        for k,v in [('epochs',2),('lora_r',8),('lora_alpha',16),('learning_rate',.0002),('weight_decay',.01)]:assert hp[k]==v
        core.save(out/'protocol.json',dict(plan_sha256=core.sha(E/'plan.json'),init_seed=args.seed,
            data_order_seed=8,source_sha256=core.sha(__file__),lora=hp,job=os.environ.get('SLURM_JOB_ID')))
    dist.barrier()
    stream=np.load(ROOT/plan['pretraining']['corpus'],mmap_mode='r');seq=2048;nblocks=(len(stream)-1)//seq
    orders={}
    def order(epoch):
        if epoch not in orders:
            orders.clear();orders[epoch]=np.random.default_rng(8+epoch).permutation(nblocks)
        return orders[epoch]
    def initialize():
        state=torch.load(out/'resume.pt',map_location='cpu',weights_only=False) if (out/'resume.pt').exists() else None
        model=core.build(state['checkpoint'] if state else 'random','cuda',args.seed)
        if state is None:
            with torch.no_grad():
                for name,p in model.named_parameters():
                    if name.endswith(('self_attn.o_proj.weight','mlp.down_proj.weight')):p.div_(math.sqrt(60))
            if rank==0:core.save(out/'initialization.json',dict(seed=args.seed,parameter_sha256=core.tensor_hash(model)))
        ddp=DDP(model,device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
        step=0
        if state:
            assert state['plan_sha256']==core.sha(E/'plan.json')
            assert core.sha(state['checkpoint'])==state['checkpoint_sha256']
            opt.load_state_dict(state['optimizer']);step=state['step']
            rng=torch.load(out/f'rng_rank{rank}.pt',map_location='cpu',weights_only=False)
            assert rng['step']==step
            torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['cuda'],local)
            del rng,state
        return model,ddp,opt,step
    def save_checkpoint(model,opt,step):
        keep=step in plan['steps'];dest=out/'checkpoints';dest.mkdir(exist_ok=True)
        path=dest/(f'step_{step}.pt' if keep else f'recovery_{(step//32)%2}.pt')
        if rank==0:
            tmp=path.with_suffix('.tmp');torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()},tmp);tmp.replace(path)
            digest=core.sha(path)
            state=dict(optimizer=opt.state_dict(),checkpoint=str(path),checkpoint_sha256=digest,step=step,plan_sha256=core.sha(E/'plan.json'))
            tmp=out/'resume.tmp';torch.save(state,tmp);tmp.replace(out/'resume.pt')
            core.save(out/'resume.json',dict(step=step,tokens=step*1048576,checkpoint=str(path),sha256=digest))
            if keep:core.save(dest/f'step_{step}.json',dict(step=step,tokens=step*1048576,sha256=digest))
        torch.save(dict(step=step,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(local)),out/f'rng_rank{rank}.pt')
        dist.barrier()
        return path
    def diagnose(step):
        source=out/'checkpoints'/f'step_{step}.pt';label=f'step_{step}';d=out/'qa'/label
        if rank<3:probe(source,d,plan['lora_seeds'][rank],plan)
        if rank==3 and not (d/'base_metrics.json').exists():
            model=core.build(str(source),'cuda');base=dict(language=core.language(model,'cuda'),qa=None,
                note='Base free generation omitted; no selection uses base QA. LM loss measured with unchanged BF16 baseline.')
            core.save(d/'base_metrics.json',base);del model;core.clear('cuda')
        dist.barrier()
        if rank<3:
            # Keep QA numerical settings identical on every checkpoint and seed.
            torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=False
            core.lora(str(source),label,plan['lora_seeds'][rank],'cuda')
        dist.barrier()
        if rank==0:
            for s in plan['lora_seeds']:
                assert (d/f'seed{s}/result.json').exists() and (d/f'probes/seed{s}/result.json').exists()
            core.save(d/'complete.json',dict(step=step,init_seed=args.seed,utc=time.time()))
            event('checkpoint_qa_complete',step=step,tokens=step*1048576)
        dist.barrier()
    model,ddp,opt,start=initialize()
    if start in plan['steps'] and not (out/'qa'/f'step_{start}'/'complete.json').exists():
        del ddp,opt,model;core.clear('cuda');diagnose(start);model,ddp,opt,start=initialize()
    history=core.load(out/'history.json') if (out/'history.json').exists() else []
    began=time.monotonic();event('pretraining_started',step=start)
    limit=2 if args.smoke else max(plan['steps'])
    for step in range(start,limit):
        rate=.003*min(1.,(step+1)/32)
        for group in opt.param_groups:group['lr']=rate
        ddp.train();opt.zero_grad(set_to_none=True);mean_loss=0.
        for micro in range(32):
            seqs=[]
            for j in range(4):
                ix=step*512+(micro*4+rank)*4+j
                block=int(order(ix//nblocks)[ix%nblocks]);off=block*seq
                seqs.append(stream[off:off+seq+1].astype(np.int64))
            tokens=torch.as_tensor(np.stack(seqs),device='cuda');x=tokens[:,:-1];y=tokens[:,1:].contiguous()
            ctx=ddp.no_sync() if micro<31 else contextlib.nullcontext()
            with ctx,torch.autocast('cuda',dtype=torch.bfloat16):
                loss=ddp(input_ids=x,labels=y,shift_labels=y,use_cache=False).loss
                assert torch.isfinite(loss)
                (loss/32).backward();mean_loss+=float(loss.detach())/32
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();done=step+1
        stopping=STOP or (E/'STOP_REQUESTED').exists() or time.time()>args.stop_at-900
        stop=torch.tensor(int(stopping),device='cuda');dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if done%8==0 or done in plan['steps'] or stop.item() or done==limit:
            ls=torch.tensor(mean_loss,device='cuda');dist.all_reduce(ls);ls/=4
            if rank==0:
                entry=dict(step=done,tokens=done*1048576,loss=float(ls),lr=rate,grad_norm=float(norm),seconds=time.monotonic()-began)
                history.append(entry);core.save(out/'history.json',history);event('pretrain',**entry)
        if done%32==0 or done in plan['steps'] or stop.item() or done==limit:save_checkpoint(model,opt,done)
        if stop.item():
            event('checkpointed_time_limit',step=done);dist.destroy_process_group();return 75
        if done in plan['steps'] and not args.smoke:
            del loss,ddp,opt,model;core.clear('cuda');diagnose(done)
            if done<max(plan['steps']):model,ddp,opt,_=initialize()
    if args.smoke:
        for name,param in list(model.named_parameters())[:1]:
            ref=param.detach().clone();dist.broadcast(ref,src=0)
            delta=torch.max(torch.abs(param-ref));dist.all_reduce(delta,op=dist.ReduceOp.MAX)
            assert float(delta)==0
        del ddp,opt,model;core.clear('cuda')
        model,ddp,opt,resumed=initialize();assert resumed==2
        if rank==0:core.save(out/'smoke_validation.json',dict(ddp_max_difference=float(delta),optimizer_resume_step=resumed,finite_loss=history[-1]['loss'],no_qa_scores_used=True))
    if rank==0:core.save(out/'complete.json',dict(init_seed=args.seed,steps=[2] if args.smoke else plan['steps'],tokens=limit*1048576,smoke=args.smoke));event('complete')
    dist.destroy_process_group();return 0


if __name__=='__main__':raise SystemExit(main())
