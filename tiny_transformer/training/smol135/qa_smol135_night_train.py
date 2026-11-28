"""Matched continuation branches. Never initializes from official weights."""
import argparse, contextlib, gc, json, math, os, shutil, signal, time
from datetime import timedelta
from pathlib import Path
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import qa_smol135_control as core
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/experiments/smol135_nersc_20261126'
STOP=False

def request_stop(*args):
    global STOP
    STOP=True

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True);ap.add_argument('--data-dir',required=True)
    ap.add_argument('--parent',required=True);ap.add_argument('--base-tokens',type=int,required=True)
    ap.add_argument('--steps',type=int,required=True);ap.add_argument('--peak-lr',type=float,default=.0006)
    ap.add_argument('--start-block',type=int,default=0);ap.add_argument('--stop-at',type=float,required=True)
    a=ap.parse_args();out=Path(a.out);parent=Path(a.parent);data_dir=Path(a.data_dir)
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    assert world==4 and a.steps>=32
    torch.cuda.set_device(local);torch.set_num_threads(4);torch.manual_seed(8)
    torch.backends.cuda.matmul.allow_tf32=True
    dist.init_process_group('nccl',timeout=timedelta(minutes=45))
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGUSR1,request_stop)
    core.OUT=out;core.report=lambda:None
    def event(stage,**kw):
        x=dict(stage=stage,rank=rank,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        core.save(out/f'status_rank{rank}.json',x)
        if rank==0:core.save(out/'status.json',x)
        print(json.dumps(x),flush=True)
    core.event=event
    if rank==0:
        out.mkdir(parents=True,exist_ok=True)
        for name in ['qa_data.json','wiki_validation.npy']:shutil.copyfile(BASE/name,out/name)
    dist.barrier()
    metadata=core.load(parent/'resume.json');web=core.load(data_dir/'web_data_ready.json')
    source=metadata['checkpoint'];assert Path(source).is_file()
    plan=dict(parameters=134515008,parent=str(parent),parent_checkpoint=source,parent_sha256=metadata['checkpoint_sha256'],
        base_tokens=a.base_tokens,total_steps=a.steps,added_tokens=a.steps*1048576,total_tokens=a.base_tokens+a.steps*1048576,
        data_dir=str(data_dir),data=web,start_block=a.start_block,sequence=2048,global_batch=512,micro=4,accumulation=32,
        optimizer=dict(name='AdamW',peak_lr=a.peak_lr,betas=[.9,.95],eps=1e-8,weight_decay=.01,clip=1.),
        optimizer_moments='carried from common parent',warmup=16,decay_start=math.floor(.8*a.steps),decay='linear final20%',
        qa_sha256=core.sha(out/'qa_data.json'),qa_seeds=core.EPOCH_SEEDS,
        qa_protocol='unchanged team LoRA2epochs, fixed2048train/128article-disjoint development',
        seed=8,tokenizer_sha256=core.sha(core.MODEL/'tokenizer.json'),model_config_sha256=core.sha(core.MODEL/'config.json'))
    if rank==0:
        assert core.sha(source)==metadata['checkpoint_sha256']
        if (out/'training_plan.json').exists():assert core.load(out/'training_plan.json')==plan
        else:core.save(out/'training_plan.json',plan)
    dist.barrier()
    data=core.load(out/'qa_data.json');per_update=1048576
    def qa(ck,label):
        bp=out/'qa'/label/'base_metrics.json'
        if rank==0 and not bp.exists():
            model=core.build(str(ck),'cuda')
            core.save(bp,dict(language=core.language(model,'cuda'),qa=core.evaluate(model,data['dev'],'cuda',bp.parent/'before_lora_dev.json')))
            del model;core.clear('cuda')
        dist.barrier()
        if rank<3:core.lora(str(ck),label,core.EPOCH_SEEDS[rank],'cuda')
        dist.barrier()
    def checkpoint(model,opt,step,keep):
        ck=out/'checkpoints'/(f'step_{step}.pt' if keep else f'recovery_{(step//16)%2}.pt');ck.parent.mkdir(exist_ok=True)
        tmp=ck.with_suffix('.tmp');torch.save({n:t.detach().cpu() for n,t in model.state_dict().items()},tmp);tmp.replace(ck)
        tmp=out/'resume.tmp';torch.save(dict(optimizer=opt.state_dict(),step=step,checkpoint=str(ck),plan=plan),tmp);tmp.replace(out/'resume.pt')
        core.save(out/'resume.json',dict(step=step,tokens=step*per_update,total_tokens=a.base_tokens+step*per_update,checkpoint=str(ck),checkpoint_sha256=core.sha(ck)))
    own=(out/'resume.pt').exists()
    state=torch.load(out/'resume.pt' if own else parent/'resume.pt',map_location='cpu',weights_only=False)
    if own:assert state['plan']==plan
    else:assert state['checkpoint']==source
    start=state['step'] if own else 0
    if start==a.steps:
        ck=state['checkpoint'];del state
        qa(ck,f'scratch_{a.base_tokens+a.steps*per_update}')
        if rank==0:event('complete',tokens=a.base_tokens+a.steps*per_update)
        dist.destroy_process_group();return
    model=core.build(state['checkpoint'],'cuda',8)
    ddp=DDP(model,device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.peak_lr,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
    opt.load_state_dict(state['optimizer']);del state
    stream=np.load(data_dir/'fineweb_edu.npy',mmap_mode='r');nblocks=(len(stream)-1)//2048;orders={}
    def order(epoch):
        if epoch not in orders:orders.clear();orders[epoch]=np.random.default_rng(8+epoch).permutation(nblocks)
        return orders[epoch]
    history=core.load(out/'history.json') if (out/'history.json').exists() else [];started=time.perf_counter()
    for step in range(start,a.steps):
        lr=a.peak_lr*min(1.,(step+1)/16);decay=math.floor(.8*a.steps)
        if step>=decay:lr=a.peak_lr*(a.steps-step-1)/max(1,a.steps-decay-1)
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);ddp.train();mean_loss=0.
        for micro in range(32):
            seqs=[]
            for j in range(4):
                ix=a.start_block+step*512+(micro*4+rank)*4+j
                block=int(order(ix//nblocks)[ix%nblocks]);off=block*2048
                seqs.append(stream[off:off+2049].astype(np.int64))
            seq=torch.as_tensor(np.stack(seqs),device='cuda');x=seq[:,:-1];y=seq[:,1:].contiguous()
            with ddp.no_sync() if micro<31 else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=ddp(input_ids=x,labels=y,shift_labels=y,use_cache=False).loss
                assert torch.isfinite(loss);(loss/32).backward();mean_loss+=float(loss.detach())/32
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();done=step+1
        stop=torch.tensor(int(STOP or time.time()>=a.stop_at or (out/'STOP_REQUESTED').exists()),device='cuda');dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if done%8==0 or done==a.steps or stop.item():
            v=torch.tensor(mean_loss,device='cuda');dist.all_reduce(v);v/=world
            if rank==0:
                entry=dict(step=done,tokens=a.base_tokens+done*per_update,added_tokens=done*per_update,loss=v.item(),lr=lr,grad_norm=float(norm),seconds=time.perf_counter()-started)
                history.append(entry);core.save(out/'history.json',history);event('pretrain',**entry)
        if done%16==0 or done==a.steps or stop.item():
            if rank==0:checkpoint(model,opt,done,done==a.steps)
            dist.barrier()
        if stop.item():
            event('checkpointed_before_stop',step=done);dist.destroy_process_group();return
    ck=str(out/'checkpoints'/f'step_{a.steps}.pt')
    del model,ddp,opt,loss;gc.collect();torch.cuda.empty_cache()
    qa(ck,f'scratch_{a.base_tokens+a.steps*per_update}')
    if rank==0:event('complete',tokens=a.base_tokens+a.steps*per_update)
    dist.destroy_process_group()

if __name__=='__main__':main()
