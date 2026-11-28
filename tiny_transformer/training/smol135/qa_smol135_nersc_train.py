"""Bounded4-A100 Smol135 study: official-like optimization, fixed QA controls.

Uses the published final checkpoint's architecture/tokenizer for both arms.
The data mixture and compressed training horizon are explicitly not a full
reproduction of SmolLM2's2T-token Nanotron training.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import signal
import shutil
import time
from datetime import timedelta
from pathlib import Path
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import qa_smol135_control as core

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/experiments/smol135_nersc_20261126'
OLD=ROOT/'output/experiments/smol135_control_20261126'
STOP=False

def stop_handler(signum,frame):
    global STOP
    STOP=True

@torch.no_grad()
def scale_residual_initialization(model):
    # Historical Nanotron standard parametrization scales row-parallel
    # residual projections by sqrt(2L); HF's Llama initializer does not.
    factor=math.sqrt(2*model.config.num_hidden_layers)
    names=[]
    for name,param in model.named_parameters():
        if name.endswith(('self_attn.o_proj.weight','mlp.down_proj.weight')):
            param.div_(factor);names.append(name)
    assert len(names)==2*model.config.num_hidden_layers
    return dict(projections=len(names),scale=1/factor,
                expected_std=model.config.initializer_range/factor,
                source_commit='1456446410cc446b92ebca990eaa61e263544e49',
                caveat='Historical Nanotron source; exact official training commit not established.')

def save_checkpoint(model,opt,step,plan,keep=True):
    path=OUT/'checkpoints'/(f'step_{step}.pt' if keep else f'recovery_{(step//16)%2}.pt')
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()},tmp);tmp.replace(path)
    state=dict(optimizer=opt.state_dict(),step=step,checkpoint=str(path),plan=plan)
    tmp=OUT/'resume.tmp';torch.save(state,tmp);tmp.replace(OUT/'resume.pt')
    core.save(OUT/'resume.json',dict(step=step,tokens=step*plan['tokens_per_update'],checkpoint=str(path),checkpoint_sha256=core.sha(path)))
    return path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1024)
    ap.add_argument('--micro',type=int,default=4);ap.add_argument('--global-batch',type=int,default=512)
    ap.add_argument('--sequence',type=int,default=2048);ap.add_argument('--warmup',type=int,default=32)
    ap.add_argument('--qa-steps',nargs='+',type=int,default=[32,128,512,1024]);a=ap.parse_args()
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local);torch.set_num_threads(4);torch.manual_seed(8)
    torch.backends.cuda.matmul.allow_tf32=True
    dist.init_process_group('nccl',timeout=timedelta(minutes=45));assert world==4
    signal.signal(signal.SIGUSR1,stop_handler);signal.signal(signal.SIGTERM,stop_handler)
    assert a.global_batch%(world*a.micro)==0
    accum=a.global_batch//(world*a.micro);per_update=a.global_batch*a.sequence
    core.OUT=OUT;OUT.mkdir(exist_ok=True)
    report=core.report
    def event(stage,**kw):
        x=dict(stage=stage,rank=rank,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        core.save(OUT/f'status_rank{rank}.json',x)
        if rank==0:core.save(OUT/'status.json',x)
        print(json.dumps(x),flush=True)
    core.event=event;core.report=lambda:None
    if rank==0:
        for f in ['qa_data.json','wiki_validation.npy']:shutil.copyfile(OLD/f,OUT/f)
    dist.barrier()
    web=core.load(OUT/'web_data_ready.json')
    plan=dict(world_size=world,model='HuggingFaceTB/SmolLM2-135M',revision=core.REV,
       parameters=134515008,model_config_sha256=core.sha(core.MODEL/'config.json'),
       tokenizer_sha256=core.sha(core.MODEL/'tokenizer.json'),global_sequences=a.global_batch,
       input_sequence_length=a.sequence,target_tokens_per_sequence=a.sequence,
       micro_per_gpu=a.micro,accumulation_per_gpu=accum,tokens_per_update=per_update,
       total_steps=a.steps,total_tokens=a.steps*per_update,seed=8,
       initialization='HF normal std=1/sqrt(576); o_proj and down_proj scaled by1/sqrt(2*30), following historical Nanotron standard parametrization.',
       optimizer=dict(type='AdamW fused',lr=.003,betas=[.9,.95],eps=1e-8,weight_decay=.01,clip=1.),
       warmup_steps=a.warmup,decay_start=math.floor(.8*a.steps),decay='linear final20%',
       dtype='FP32 master parameters, Adam states and accumulated/all-reduced gradients; BF16 matmuls',
       data=web,qa_steps=a.qa_steps,qa_seeds=core.EPOCH_SEEDS,qa_data_sha256=core.sha(OUT/'qa_data.json'),
       official_config_source=core.load(OUT/'official_config_source.json'),
       differences_from_official=['4 GPUs + accumulation instead of64-way data parallelism; effective512 sequences preserved.',
          'Final published checkpoint RoPE theta100000 retained for architecture-matched QA; released initial training config uses10000.',
          'Final model maximum context8192 retained; pretraining input length2048 matches released training YAML.',
          'Budget compressed to1024updates; warmup32 instead of2000; last20%linear decay retained.',
          'Filtered FineWeb-Edu300M-token pool, not the full official mixed2T-token stream.',
          'Transformers+DDP with FP32 master weights; not a bitwise reproduction of Nanotron initialization/kernels.',
          'QA uses team LoRA recipe rather than official SFT+DPO.'])
    if rank==0:
        if (OUT/'training_plan.json').exists():assert core.load(OUT/'training_plan.json')==plan
        else:core.save(OUT/'training_plan.json',plan)
        core.save(OUT/'pretrain_plan.json',plan)
        core.save(OUT/'data_ready.json',dict(qa_data_sha256=core.sha(OUT/'qa_data.json'),qa_train=2048,qa_dev=128,
             corpus=web,prompt='BOS + Context / Question / Answer; full short paragraphs',
             test='Historical article-disjoint development only; reserved test not loaded.'))
    dist.barrier()
    data=core.load(OUT/'qa_data.json')
    def qa(source,label):
        # Compute the shared base metrics once. Each of three ranks then trains
        # one independent adapter. Rank-specific status files prevent races.
        basepath=OUT/'qa'/label/'base_metrics.json'
        if rank==0 and not basepath.exists():
            model=core.build(source,'cuda')
            core.save(basepath,dict(language=core.language(model,'cuda'),
                qa=core.evaluate(model,data['dev'],'cuda',basepath.parent/'before_lora_dev.json')))
            del model;core.clear('cuda')
        dist.barrier()
        if rank<len(core.EPOCH_SEEDS):core.lora(source,label,core.EPOCH_SEEDS[rank],'cuda')
        dist.barrier()
        if rank==0:report()
        dist.barrier()
    qa('official','official_cuda')
    if rank==0:
        scores=[core.load(OUT/'qa'/'official_cuda'/f'seed{s}'/'result.json')['dev']['f1'] for s in core.EPOCH_SEEDS]
        assert np.median(scores)>=20,'Official positive control failed.'
    dist.barrier()

    def initialize():
        state=torch.load(OUT/'resume.pt',map_location='cpu',weights_only=False) if (OUT/'resume.pt').exists() else None
        model=core.build(state['checkpoint'] if state else 'random','cuda',8)
        if state is None:
            init=scale_residual_initialization(model)
            if rank==0:core.save(OUT/'initialization.json',dict(**init,parameter_sha256=core.tensor_hash(model)))
        ddp=DDP(model,device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
        step=0
        if state:
            assert state['plan']==plan
            opt.load_state_dict(state['optimizer']);step=state['step'];del state
        return model,ddp,opt,step

    model,ddp,opt,startstep=initialize()
    if startstep in a.qa_steps and any(not (OUT/'qa'/f'scratch_{startstep*per_update}'/f'seed{s}'/'result.json').exists() for s in core.EPOCH_SEEDS):
        ck=str(OUT/'checkpoints'/f'step_{startstep}.pt')
        del model,ddp,opt;core.clear('cuda')
        qa(ck,f'scratch_{startstep*per_update}')
        model,ddp,opt,startstep=initialize()
    stream=np.load(OUT/'fineweb_edu.npy',mmap_mode='r');nblocks=(len(stream)-1)//a.sequence
    orders={}
    def order(epoch):
        if epoch not in orders:
            orders.clear();orders[epoch]=np.random.default_rng(8+epoch).permutation(nblocks)
        return orders[epoch]
    history=core.load(OUT/'history.json') if (OUT/'history.json').exists() else []
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for step in range(startstep,a.steps):
        rate=.003*min(1.,(step+1)/a.warmup)
        decay=math.floor(.8*a.steps)
        if step>=decay:rate=.003*(a.steps-step-1)/max(1,a.steps-decay-1)
        for g in opt.param_groups:g['lr']=rate
        opt.zero_grad(set_to_none=True);ddp.train();mean_loss=0.
        for micro in range(accum):
            seqs=[]
            for j in range(a.micro):
                ix=step*a.global_batch+(micro*world+rank)*a.micro+j
                block=int(order(ix//nblocks)[ix%nblocks]);off=block*a.sequence
                seqs.append(stream[off:off+a.sequence+1].astype(np.int64))
            s=torch.as_tensor(np.stack(seqs),device='cuda');x=s[:,:-1];y=s[:,1:].contiguous()
            ctx=ddp.no_sync() if micro+1<accum else contextlib.nullcontext()
            with ctx,torch.autocast('cuda',dtype=torch.bfloat16):
                loss=ddp(input_ids=x,labels=y,shift_labels=y,use_cache=False).loss
                assert torch.isfinite(loss)
                (loss/accum).backward();mean_loss+=float(loss.detach())/accum
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        done=step+1
        stop=torch.tensor(int(STOP or (OUT/'STOP_REQUESTED').exists()),device='cuda');dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if done%8==0 or done in a.qa_steps or stop.item():
            value=torch.tensor(mean_loss,device='cuda');dist.all_reduce(value);value/=world
            torch.cuda.synchronize();elapsed=time.perf_counter()-started
            if rank==0:
                entry=dict(step=done,tokens=done*per_update,loss=value.item(),lr=rate,grad_norm=float(norm),
                   session_tokens_per_second=(done-startstep)*per_update/elapsed,seconds=elapsed,
                   approximate_corpus_passes=done*per_update/web['target_tokens'],peak_GiB=torch.cuda.max_memory_allocated()/2**30)
                history.append(entry);core.save(OUT/'history.json',history);event('pretrain',**entry)
        if done%16==0 or done in a.qa_steps or stop.item():
            if rank==0:save_checkpoint(model,opt,done,plan,keep=done in a.qa_steps)
            dist.barrier()
        if stop.item():
            event('checkpointed_before_stop',step=done,tokens=done*per_update)
            dist.destroy_process_group();return
        if done in a.qa_steps:
            ck=str(OUT/'checkpoints'/f'step_{done}.pt')
            del model,ddp,opt,loss;gc.collect();torch.cuda.empty_cache()
            qa(ck,f'scratch_{done*per_update}')
            if done<a.steps:model,ddp,opt,_=initialize()
    if rank==0:
        event('complete',tokens=a.steps*per_update);report()
    dist.destroy_process_group()

if __name__=='__main__':main()
