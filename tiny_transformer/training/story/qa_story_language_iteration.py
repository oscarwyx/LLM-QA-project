"""Language-only iteration after diagnostics; continued pretraining, not QA SFT.
Same 4.24M architecture/tokenizer. Complete short documents with explicit EOS.
This changes corpus and batching: diagnostic adaptation, not a causal ablation.
"""
STORY=BASE/'tiny_qa_lora_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_story_language')
STORY.mkdir(exist_ok=False)
story_script=BASE/'qa_story_language_iteration.py'
if story_script.exists(): shutil.copy2(story_script,STORY/'experiment.py')
story_cfg=dict(token_budget=20000000,batch_size=16,lr=3e-4,min_lr=1e-4,
               warmup_steps=200,weight_decay=.01,seed=4217,max_document_tokens=255,
               training_document_cap=100000,snapshot_tokens=[0,5000000,10000000,20000000])
story_cache=BASE/'tinystories_cache';story_cache.mkdir(exist_ok=True)
repo='roneneldan/TinyStories'
response=requests.get(f'https://huggingface.co/api/datasets/{repo}/revision/refs%2Fconvert%2Fparquet',timeout=90)
response.raise_for_status(); story_info=response.json(); story_revision=story_info['sha']
story_paths=[s['rfilename'] for s in story_info['siblings']]
story_sources=[]
def story_load(split,number=0):
    paths=sorted(p for p in story_paths if f'/{split}/' in p and p.endswith('.parquet'))
    name=paths[number]; target=story_cache/(split+'_'+Path(name).name)
    url=f'https://huggingface.co/datasets/{repo}/resolve/{story_revision}/{name}'
    if not target.exists():
        print('STORY_DOWNLOAD',name,flush=True)
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with target.open('wb') as f:
                for chunk in r.iter_content(2**20): f.write(chunk)
    story_sources.append(dict(url=url,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    return pq.read_table(target,columns=['text'])['text'].to_pylist()

story_val_texts=story_load('validation')
story_val_hashes={paragraph_key(t) for t in story_val_texts}
story_val=[]
for i,t in enumerate(story_val_texts):
    ids=tokenizer.encode(t).ids
    if 80<=len(ids)<=253 and PT_UNK not in ids:
        story_val.append(dict(index=i,text=t,ids=[BOS]+ids+[EOS],hash=paragraph_key(t)))
random.Random(4218).shuffle(story_val)
assert len(story_val)>=512
story_dev=story_val[:128]
story_audit=story_val[128:160]  # sealed until the final checkpoint/configuration is chosen
story_probe=[]
for i,r in enumerate(story_dev[:24]):
    story_probe.append(dict(qid=f'story_dev_{i}',kind='story_continuation',ids=r['ids'][:49],
                            prompt=tokenizer.decode(r['ids'][1:49]),reference=r['text']))
for i,p in enumerate([
    'The scientist repeated the experiment because',
    'The city is located near a river and',
    'Anna lost her red ball in the garden. She asked her brother to help her find it. Her brother',
    'The dog was hungry, so the little girl',
    'Ben wanted to go outside, but it was raining. He decided to',
    'A small bird fell out of its nest. Lily saw the bird and',
    'Sam put his book on the table. When he came back,',
    'The two friends wanted to bake a cake. First, they']):
    story_probe.append(dict(qid=f'plain_{i}',kind='plain_continuation',ids=[BOS]+tokenizer.encode(p).ids,prompt=p))
story_probe.extend(diag_probes[:6])
story_probe.extend([p for p in diag_probes if p['kind']=='squad_qa'][:6])
assert max(len(p['ids']) for p in story_probe)<=192
(STORY/'development_probes.json').write_text(json.dumps(story_probe,indent=2,ensure_ascii=False))
(STORY/'sealed_audit_prompts.json').write_text(json.dumps(story_audit,indent=2,ensure_ascii=False))

story_texts=story_load('train')
order=np.random.default_rng(4219).permutation(len(story_texts))
story_train=[]; story_seen=set(); story_reject_length=0
for j in order:
    t=story_texts[int(j)]; key=paragraph_key(t)
    if key in story_val_hashes or key in story_seen: continue
    ids=tokenizer.encode(t).ids
    if not 50<=len(ids)<=253 or PT_UNK in ids:
        story_reject_length+=1;continue
    story_seen.add(key)
    story_train.append(dict(index=int(j),ids=[BOS]+ids+[EOS],hash=key))
    if len(story_train)%20000==0: print('STORY_PREP',len(story_train),flush=True)
    if len(story_train)>=story_cfg['training_document_cap']: break
del story_texts
assert len(story_train)>20000
story_unique_tokens=sum(len(r['ids'])-1 for r in story_train)
story_metadata=dict(config=story_cfg,base_checkpoint=str(diag_ckpt),model=asdict(diag_model.config),
                    tokenizer_sha256=hashlib.sha256((START/'tokenizer.json').read_bytes()).hexdigest(),
                    sources=story_sources,revision=story_revision,unique_training_documents=len(story_train),
                    unique_training_target_tokens=story_unique_tokens,excluded_length_or_unknown=story_reject_length,
                    validation_n=len(story_dev),sealed_audit_n=len(story_audit),
                    limitations=['Adaptation changes corpus and complete-document batching; not a causal ablation.',
                                 'Short-story fluency is not evidence of Wikipedia QA capability.',
                                 'Exact normalized validation duplicates removed; near duplicates not audited.',
                                 'No pretrained external weights, LoRA, QA labels or instruction tuning.'])
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
(STORY/'training_manifest.json').write_text(json.dumps([dict(index=r['index'],hash=r['hash']) for r in story_train]))
tokenizer.save(str(STORY/'tokenizer.json'))
print('STORY_DATA_READY',len(story_train),story_unique_tokens,'OUT',STORY,flush=True)

def story_collate(rows):
    n=max(len(r['ids'])-1 for r in rows)
    x=torch.full((len(rows),n),PAD,dtype=torch.long); y=torch.full_like(x,-100)
    for i,r in enumerate(rows):
        ids=torch.tensor(r['ids']);x[i,:len(ids)-1]=ids[:-1];y[i,:len(ids)-1]=ids[1:]
    return x,y
story_train_loader=DataLoader(story_train,batch_size=16,shuffle=True,num_workers=0,
                              collate_fn=story_collate,generator=torch.Generator().manual_seed(4220))
story_val_loader=DataLoader(story_dev,batch_size=16,collate_fn=story_collate)
story_model=copy.deepcopy(diag_model)
story_optimizer=story_model.configure_optimizer(story_cfg['lr'],story_cfg['weight_decay'])
story_history=[];story_generations=[];story_tokens=0;story_step=0;story_epoch=0
story_began=time.perf_counter()
@torch.inference_mode()
def story_eval(rows):
    story_model.eval(); total=0.;n=0
    for x,y in DataLoader(rows,batch_size=16,collate_fn=story_collate):
        x,y=x.to(device),y.to(device);_,loss=story_model(x,y);count=int((y!=-100).sum())
        total+=float(loss)*count;n+=count
    return total/n
def story_snapshot():
    row=dict(step=story_step,additional_target_tokens=story_tokens,epochs_started=story_epoch,
             validation_nll=story_eval(story_dev),training_subset_nll=story_eval(story_train[:128]),
             seconds=time.perf_counter()-story_began)
    story_history.append(row)
    for i,p in enumerate(story_probe):
        for mode in ['greedy','topp']:
            story_generations.append(dict(step=story_step,additional_target_tokens=story_tokens,
                                           qid=p['qid'],kind=p['kind'],prompt=p['prompt'],decoding=mode,
                                           **diag_generate(story_model,p['ids'],mode,96,9000+i)))
    (STORY/'history.json').write_text(json.dumps(story_history,indent=2))
    (STORY/'generations.json').write_text(json.dumps(story_generations,indent=2,ensure_ascii=False))
    if story_step:
        torch.save(dict(model=cpu_state(story_model),model_config=asdict(story_model.config),
                        optimizer=story_optimizer.state_dict(),step=story_step,target_tokens=story_tokens,
                        config=story_cfg,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),
                   STORY/f'checkpoint_{story_tokens}.pt')
    print('STORY_SNAPSHOT',json.dumps(row),flush=True)
    for r in story_generations[-88:][:4]:print('STORY_GENERATION',json.dumps(r,ensure_ascii=False),flush=True)
story_snapshot()
next_snapshot=5000000;running_loss=0.;running_count=0
while story_tokens<story_cfg['token_budget']:
    story_epoch+=1
    for x,y in story_train_loader:
        story_step+=1;x,y=x.to(device),y.to(device)
        progress=min(1.,story_tokens/story_cfg['token_budget'])
        lr=story_cfg['min_lr']+(story_cfg['lr']-story_cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))
        lr*=min(1.,story_step/story_cfg['warmup_steps'])
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        _,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('story loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        if not torch.isfinite(grad):raise FloatingPointError('story gradient')
        story_optimizer.step();count=int((y!=-100).sum());story_tokens+=count
        running_loss+=float(loss.detach())*count;running_count+=count
        if story_step%500==0:
            print('STORY_TRAIN',story_step,story_tokens,running_loss/running_count,flush=True)
            running_loss=0.;running_count=0
        if story_tokens>=next_snapshot:
            story_snapshot();next_snapshot=10000000 if next_snapshot==5000000 else 20000000 if next_snapshot==10000000 else float('inf')
        if story_tokens>=story_cfg['token_budget']:break

def story_export_report():
    parts=['<!doctype html><meta charset="utf-8"><title>Story language iteration</title>',
           '<style>body{max-width:1050px;margin:30px auto;font:16px system-ui}pre{white-space:pre-wrap;background:#f5f5f5;padding:12px}</style>',
           '<h1>Short-story continued pretraining, same model/tokenizer</h1>',
           '<p>Development prompts only. Fluency does not imply factuality or QA ability.</p>',
           '<pre>'+html.escape(json.dumps(story_history,indent=2))+'</pre>']
    for p in story_probe:
        parts+=['<h2>'+html.escape(p['qid'])+'</h2><pre>'+html.escape(p['prompt'])+'</pre>']
        for r in story_generations:
            if r['qid']==p['qid']:parts+=['<b>'+str(r['additional_target_tokens'])+' / '+r['decoding']+'</b><pre>'+html.escape(r['output'])+'</pre>']
    (STORY/'report.html').write_text('\n'.join(parts))
story_export_report()
print('STORY_ITERATION_COMPLETE',STORY,flush=True)
from google.colab import files
story_result=STORY/'inspection_bundle.json'
story_result.write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
files.download(str(story_result))
